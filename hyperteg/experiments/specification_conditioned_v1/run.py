from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from hyperteg.data.loaders import load_text_evidence_samples
from hyperteg.data.image_split import make_image_disjoint_split, split_audit
from hyperteg.evaluation.metrics import aggregate_rows, row_metrics
from hyperteg.evaluation.reliability import risk_coverage_curve, select_support_threshold
from hyperteg.hypergraph.builders import build_text_evidence_hypergraph
from hyperteg.scoring.selector import lexical_answer_select, package_selection
from hyperteg.scoring.verification_score import (
    classify_deployment_state,
    structured_verification_score,
)

from .asset_adapters import ADAPTER_CHOICES, adapt_candidate_index, adapt_samples
from .runtime import (
    CALIBRATION_SOURCES,
    FIXED_VLM_SOURCES,
    asset_paths,
    candidate_index,
    frozen_selection_weights,
    load_config,
    load_proposals,
    prediction_from_selection,
    proposal_paths,
)
from .specification import final_structure_policy, select_specification_conditioned


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _method_record(
    sample,
    answer: str,
    selection,
    *,
    method: str,
    candidate_nodes,
    query,
    hyperedges,
    support_threshold: float | None,
) -> dict[str, Any]:
    prediction = prediction_from_selection(sample.sample_id, answer, selection, method=method)
    selected_nodes = list(selection.get("nodes", []))
    verification = structured_verification_score(
        answer,
        selected_nodes,
        candidate_nodes,
        query,
        hyperedges,
        objective=selection.get("objective"),
    )
    record = {
        "selected_node_ids": list(selection.get("node_ids", [])),
        "selected_text": [node.text for node in selected_nodes],
        "metrics": row_metrics(sample, prediction),
        "specification": selection.get("metadata", {}).get("specification", {}),
        "operation": selection.get("metadata", {}).get("specification_operation", ""),
        "verification": verification.to_dict(),
    }
    if support_threshold is not None:
        record["deployment_state"] = classify_deployment_state(
            answer,
            candidate_nodes,
            selected_nodes,
            query,
            verification,
            support_threshold=support_threshold,
        )
    return record


def _aggregate(rows: list[dict[str, Any]], result_key: str) -> dict[str, Any]:
    metric_rows = [row[result_key]["metrics"] for row in rows]
    result = aggregate_rows(metric_rows)
    result["n"] = len(rows)
    result["operation_counts"] = dict(Counter(row[result_key]["operation"] for row in rows))
    return result


def _summary(rows: list[dict[str, Any]], sources: tuple[str, ...]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for dataset in ("totaltext", "ctw1500"):
        for source in sources:
            current = [row for row in rows if row["dataset"] == dataset and row["source"] == source]
            by_query_stratum = {}
            for stratum in sorted({row["reported_query_stratum"] for row in current}):
                subset = [row for row in current if row["reported_query_stratum"] == stratum]
                by_query_stratum[stratum] = {
                    "uniform_lexical": _aggregate(subset, "uniform_lexical"),
                    "specification_conditioned": _aggregate(subset, "specification_conditioned"),
                }
            output[f"{dataset}|{source}"] = {
                "uniform_lexical": _aggregate(current, "uniform_lexical"),
                "specification_conditioned": _aggregate(current, "specification_conditioned"),
                "by_reported_query_stratum": by_query_stratum,
            }
    return output


def _threshold_inputs(rows: list[dict[str, Any]]) -> list[dict[str, float]]:
    inputs: list[dict[str, float]] = []
    for row in rows:
        if row["source"] not in CALIBRATION_SOURCES:
            continue
        record = row["specification_conditioned"]
        inputs.append(
            {
                "answer_accuracy": float(record["metrics"]["answer_accuracy"]),
                "evidence_recall": float(record["metrics"]["evidence_recall"]),
                "verification_score": float(record["verification"]["score"]),
            }
        )
    return inputs


def _risk_curves(rows: list[dict[str, Any]], sources: tuple[str, ...]) -> dict[str, list[dict[str, float]]]:
    output: dict[str, list[dict[str, float]]] = {}
    for dataset in ("totaltext", "ctw1500"):
        for source in sources:
            current = [row for row in rows if row["dataset"] == dataset and row["source"] == source]
            for method in ("uniform_lexical", "specification_conditioned"):
                flattened = [
                    {
                        "verification_score": row[method]["verification"]["score"],
                        "answer_accuracy": row[method]["metrics"]["answer_accuracy"],
                        "evidence_recall": row[method]["metrics"]["evidence_recall"],
                    }
                    for row in current
                ]
                output[f"{dataset}|{source}|{method}"] = risk_coverage_curve(flattened)
    return output


def _deployment_summary(rows: list[dict[str, Any]], sources: tuple[str, ...]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for dataset in ("totaltext", "ctw1500"):
        for source in sources:
            current = [row["specification_conditioned"] for row in rows if row["dataset"] == dataset and row["source"] == source]
            state_counts = Counter(record.get("deployment_state", "unassigned") for record in current)
            supported = [record for record in current if record.get("deployment_state") == "supported"]
            output[f"{dataset}|{source}"] = {
                "n": len(current),
                "state_counts": dict(state_counts),
                "state_rates": {
                    state: count / len(current) if current else 0.0
                    for state, count in sorted(state_counts.items())
                },
                "supported_answer_accuracy": (
                    sum(record["metrics"]["answer_accuracy"] for record in supported) / len(supported)
                    if supported else 0.0
                ),
                "supported_zero_evidence_recall_rate": (
                    sum(record["metrics"]["zero_evidence_recall_rate"] for record in supported) / len(supported)
                    if supported else 0.0
                ),
            }
    return output


def _evaluate_split(
    dataset,
    samples,
    active_ids,
    candidates,
    proposals,
    thresholds,
    source_names,
    *,
    limit: int | None = None,
    support_threshold: float | None = None,
) -> list[dict[str, Any]]:
    k_max = int(thresholds.get("K", 20))
    weights = frozen_selection_weights(thresholds)
    gamma_h = float(thresholds.get("gamma_h", 1.0))
    rows = []
    selected_samples = [sample for sample in samples if sample.sample_id in active_ids]
    if limit is not None:
        selected_samples = selected_samples[:limit]
    for sample in selected_samples:
        nodes = candidates.get(sample.sample_id, [])
        # The specification-derived query is the only inference input used to
        # construct query-dependent graph structures.
        specification, spec_query, _ = select_specification_conditioned(
            [], sample.question, [], candidate_answer="", k_max=k_max, weights=weights, gamma_h=gamma_h
        )
        graph = build_text_evidence_hypergraph(nodes, spec_query, thresholds)
        for source in source_names:
            proposal = proposals[source].get(sample.sample_id)
            answer = proposal.answer_text if proposal is not None else ""
            specification, spec_query, spec_selection = select_specification_conditioned(
                nodes, sample.question, graph.hyperedges, candidate_answer=answer, k_max=k_max, weights=weights, gamma_h=gamma_h
            )
            lexical_selection = package_selection(
                nodes,
                spec_query,
                graph.hyperedges,
                selected_nodes=lexical_answer_select(nodes, answer, k=1),
                weights=weights,
                gamma_h=gamma_h,
                candidate_answer=answer,
            )
            lexical_selection.setdefault("metadata", {})
            lexical_selection["metadata"]["specification_operation"] = "uniform_lexical"
            lexical_record = _method_record(
                sample,
                answer,
                lexical_selection,
                method="uniform_lexical",
                candidate_nodes=nodes,
                query=spec_query,
                hyperedges=graph.hyperedges,
                support_threshold=support_threshold,
            )
            spec_record = _method_record(
                sample,
                answer,
                spec_selection,
                method="specification_conditioned",
                candidate_nodes=nodes,
                query=spec_query,
                hyperedges=graph.hyperedges,
                support_threshold=support_threshold,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "sample_id": sample.sample_id,
                    "image_id": sample.image_id,
                    "source": source,
                    # This stored benchmark field is retained only for offline
                    # query-stratified reporting; it never reaches inference.
                    "reported_query_stratum": sample.task_type,
                    "question": sample.question,
                    "candidate_answer": answer,
                    "uniform_lexical": lexical_record,
                    "specification_conditioned": spec_record,
                }
            )
    return rows


def run(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    asset_root = Path(args.asset_root)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Refusing to reuse non-empty output directory: {output_dir}. Pass --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = asset_paths(asset_root)
    candidate_overrides = {
        "totaltext": Path(args.candidate_totaltext) if args.candidate_totaltext else None,
        "ctw1500": Path(args.candidate_ctw1500) if args.candidate_ctw1500 else None,
    }
    source_names = tuple(args.sources) if args.sources else FIXED_VLM_SOURCES
    unknown_sources = sorted(set(source_names) - set(FIXED_VLM_SOURCES))
    if unknown_sources:
        raise ValueError(f"Unknown fixed VLM sources: {', '.join(unknown_sources)}")
    rows = {"validation": [], "test": []}
    split_records: dict[str, dict[str, Any]] = {}
    dataset_contexts: dict[str, dict[str, Any]] = {}
    for dataset in ("totaltext", "ctw1500"):
        thresholds = load_config(project_root / "configs" / f"hyperteg_{dataset}_noise.yaml").get("thresholds", {})
        samples = adapt_samples(
            load_text_evidence_samples(paths[dataset]["benchmark"]), args.sample_id_adapter
        )
        split = make_image_disjoint_split(samples, validation_fraction=0.2, seed=20260721)
        split_records[dataset] = {"split": split.to_dict(), "audit": split_audit(samples, split)}
        candidate_path = candidate_overrides[dataset] or paths[dataset]["candidates"]
        candidates = adapt_candidate_index(
            candidate_index(candidate_path), dataset, args.sample_id_adapter
        )
        proposals = load_proposals(proposal_paths(project_root, asset_root, dataset))
        missing = {
            source: len(set(split.test_sample_ids) - set(proposals[source]))
            for source in source_names
        }
        if any(missing.values()):
            raise ValueError(f"Missing fixed test proposals: {missing}")
        print(f"[assets] {dataset}: samples={len(samples)} candidates={len(candidates)}", flush=True)
        dataset_contexts[dataset] = {
            "thresholds": thresholds,
            "samples": samples,
            "split": split,
            "candidates": candidates,
            "proposals": proposals,
        }
        rows["validation"].extend(
            _evaluate_split(
                dataset, samples, set(split.validation_sample_ids), candidates, proposals, thresholds, source_names,
                limit=args.limit_per_split,
            )
        )
    threshold_report = select_support_threshold(_threshold_inputs(rows["validation"]))
    support_threshold = float(threshold_report["selected_threshold"])
    for dataset, context in dataset_contexts.items():
        rows["test"].extend(
            _evaluate_split(
                dataset,
                context["samples"],
                set(context["split"].test_sample_ids),
                context["candidates"],
                context["proposals"],
                context["thresholds"],
                source_names,
                limit=args.limit_per_split,
                support_threshold=support_threshold,
            )
        )
    for split_name, split_rows in rows.items():
        _write_jsonl(output_dir / "predictions" / f"{split_name}_rows.jsonl", split_rows)
        _write_json(output_dir / "metrics" / f"{split_name}_summary.json", _summary(split_rows, source_names))
    _write_json(output_dir / "protocol" / "image_disjoint_splits.json", split_records)
    _write_json(output_dir / "protocol" / "validation_threshold.json", threshold_report)
    _write_json(output_dir / "metrics" / "risk_coverage.json", _risk_curves(rows["test"], source_names))
    _write_json(output_dir / "metrics" / "deployment_summary.json", _deployment_summary(rows["test"], source_names))
    _write_json(
        output_dir / "manifest.json",
        {
            "experiment": "evispec_structured_constraints_v1",
            "description": "Final EviSpec evaluation with specification-activated attribute, relation, grouping, and set constraints over fixed OCR candidates and saved VLM answers.",
            "fixed_sources": list(source_names),
            "k_max": 20,
            "test_rows": len(rows["test"]),
            "validation_rows": len(rows["validation"]),
            "stored_task_label_used_for_inference": False,
            "query_strata_used_for_reporting_only": True,
            "structure_policy": final_structure_policy(),
            "candidate_level_training": False,
            "support_threshold": support_threshold,
            "support_threshold_selection_sources": list(CALIBRATION_SOURCES),
            "support_threshold_selection_split": "image-disjoint validation",
            "candidate_files": {
                dataset: str(candidate_overrides[dataset] or paths[dataset]["candidates"])
                for dataset in ("totaltext", "ctw1500")
            },
            "sample_id_adapter": args.sample_id_adapter,
            "uniform_lexical_control": "The same fixed answer and OCR pool are used for every sample.",
        },
    )
    print(f"[done] validation_rows={len(rows['validation'])} test_rows={len(rows['test'])}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Run the final specification-conditioned EviSpec protocol.")
    parser.add_argument("--project_root", default=str(release_root))
    parser.add_argument("--asset_root", default=str(release_root / "data" / "artifacts"))
    parser.add_argument("--output_dir", default=str(release_root / "results" / "runs" / "evispec"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit_per_split", type=int, help="Optional per-dataset smoke limit for each split.")
    parser.add_argument("--sources", nargs="+", choices=FIXED_VLM_SOURCES, help="Fixed VLM proposal sources to evaluate; defaults to all five.")
    parser.add_argument("--candidate_totaltext", help="Optional TotalText OCR candidate file override.")
    parser.add_argument("--candidate_ctw1500", help="Optional CTW1500 OCR candidate file override.")
    parser.add_argument(
        "--sample_id_adapter",
        "--sample-id-adapter",
        dest="sample_id_adapter",
        choices=ADAPTER_CHOICES,
        default="none",
        help="Explicit in-memory sample-ID compatibility adapter for a versioned asset bundle.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
