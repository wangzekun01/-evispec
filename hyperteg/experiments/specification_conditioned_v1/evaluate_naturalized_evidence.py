"""Evaluate specification-conditioned evidence selection on held-out rewrites.

The experiment reuses fixed OCR candidates, saved VLM answers, and reference
evidence from the main protocol.  It replaces only the question passed to
inference with a human-validated rewrite.  The stored task type is retained for
offline reporting and audit checks only; it is not an inference input.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from hyperteg.data.image_split import make_image_disjoint_split
from hyperteg.data.loaders import load_text_evidence_samples
from hyperteg.hypergraph.builders import build_text_evidence_hypergraph
from hyperteg.scoring.selector import lexical_answer_select, package_selection

from .asset_adapters import ADAPTER_CHOICES, adapt_candidate_index, adapt_samples
from .run import _method_record, _summary, _write_json, _write_jsonl
from .runtime import (
    FIXED_VLM_SOURCES,
    asset_paths,
    candidate_index,
    frozen_selection_weights,
    load_config,
    load_proposals,
    proposal_paths,
)
from .specification import final_structure_policy, select_specification_conditioned


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _held_out_rewrites(path: Path) -> list[dict[str, Any]]:
    rows = [
        row
        for row in _read_jsonl(path)
        if row.get("parser_variant") == "final_parser" and row.get("split") == "test"
    ]
    if not rows:
        raise ValueError("No held-out final-parser rewrites found in paraphrase source.")
    missing = [row.get("ood_id", "<missing>") for row in rows if not str(row.get("natural_paraphrase", "")).strip()]
    if missing:
        raise ValueError(f"Held-out rewrites with empty text: {missing[:5]}")
    identifiers = [str(row.get("ood_id", "")) for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("The paraphrase source contains duplicate ood_id values.")
    return rows


def _evaluate_dataset(
    dataset: str,
    rewrites: list[dict[str, Any]],
    *,
    project_root: Path,
    asset_root: Path,
    source_names: tuple[str, ...],
    sample_id_adapter: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths = asset_paths(asset_root)[dataset]
    thresholds = load_config(project_root / "configs" / f"hyperteg_{dataset}_noise.yaml").get("thresholds", {})
    k_max = int(thresholds.get("K", 20))
    weights = frozen_selection_weights(thresholds)
    gamma_h = float(thresholds.get("gamma_h", 1.0))
    samples = adapt_samples(load_text_evidence_samples(paths["benchmark"]), sample_id_adapter)
    by_sample_id = {sample.sample_id: sample for sample in samples}
    split = make_image_disjoint_split(samples, validation_fraction=0.2, seed=20260721)
    test_ids = set(split.test_sample_ids)
    candidates = adapt_candidate_index(
        candidate_index(paths["candidates"]), dataset, sample_id_adapter
    )
    proposals = load_proposals(proposal_paths(project_root, asset_root, dataset))
    missing_proposals = {
        source: sorted({str(row["sample_id"]) for row in rewrites} - set(proposals[source]))
        for source in source_names
    }
    if any(missing_proposals.values()):
        details = {source: ids[:5] for source, ids in missing_proposals.items() if ids}
        raise ValueError(f"Missing saved VLM proposals for held-out rewrites: {details}")

    output_rows: list[dict[str, Any]] = []
    for rewrite in rewrites:
        sample_id = str(rewrite["sample_id"])
        source_sample = by_sample_id.get(sample_id)
        if source_sample is None:
            raise KeyError(f"Paraphrase sample_id is absent from the current benchmark: {sample_id}")
        if sample_id not in test_ids:
            raise ValueError(f"Paraphrase sample_id is outside the current fixed test split: {sample_id}")
        if str(source_sample.image_id) != str(rewrite["image_id"]):
            raise ValueError(f"Image mismatch for held-out paraphrase {rewrite['ood_id']}")
        if source_sample.question != str(rewrite["original_question"]):
            raise ValueError(f"Original-question mismatch for held-out paraphrase {rewrite['ood_id']}")

        paraphrased_sample = replace(source_sample, question=str(rewrite["natural_paraphrase"]))
        nodes = candidates.get(sample_id, [])
        _, graph_query, _ = select_specification_conditioned(
            [], paraphrased_sample.question, [], candidate_answer="", k_max=k_max, weights=weights, gamma_h=gamma_h
        )
        graph = build_text_evidence_hypergraph(nodes, graph_query, thresholds)
        for source in source_names:
            answer = proposals[source][sample_id].answer_text
            _, spec_query, spec_selection = select_specification_conditioned(
                nodes,
                paraphrased_sample.question,
                graph.hyperedges,
                candidate_answer=answer,
                k_max=k_max,
                weights=weights,
                gamma_h=gamma_h,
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
            output_rows.append(
                {
                    "ood_id": str(rewrite["ood_id"]),
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "image_id": source_sample.image_id,
                    # Reporting-only metadata; no task label is passed to either selector.
                    "reported_query_stratum": source_sample.task_type,
                    "source": source,
                    "original_question": source_sample.question,
                    "paraphrased_question": paraphrased_sample.question,
                    "candidate_answer": answer,
                    "uniform_lexical": _method_record(
                        paraphrased_sample,
                        answer,
                        lexical_selection,
                        method="uniform_lexical",
                        candidate_nodes=nodes,
                        query=spec_query,
                        hyperedges=graph.hyperedges,
                        support_threshold=None,
                    ),
                    "specification_conditioned": _method_record(
                        paraphrased_sample,
                        answer,
                        spec_selection,
                        method="specification_conditioned",
                        candidate_nodes=nodes,
                        query=spec_query,
                        hyperedges=graph.hyperedges,
                        support_threshold=None,
                    ),
                }
            )
    audit = {
        "dataset": dataset,
        "held_out_rewrites": len(rewrites),
        "base_samples": len({str(row["sample_id"]) for row in rewrites}),
        "images": len({str(row["image_id"]) for row in rewrites}),
        "rewrite_operations": dict(Counter(row["task_type"] for row in rewrites)),
        "all_samples_in_current_test_split": True,
        "stored_task_label_used_for_inference": False,
    }
    return output_rows, audit


def run(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    asset_root = Path(args.asset_root)
    paraphrase_source = Path(args.paraphrase_source)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Refusing to reuse non-empty output directory: {output_dir}. Pass --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_names = tuple(args.sources) if args.sources else FIXED_VLM_SOURCES
    rewrites = _held_out_rewrites(paraphrase_source)
    unknown_sources = sorted(set(source_names) - set(FIXED_VLM_SOURCES))
    if unknown_sources:
        raise ValueError(f"Unknown fixed VLM sources: {', '.join(unknown_sources)}")

    rows: list[dict[str, Any]] = []
    audits: dict[str, dict[str, Any]] = {}
    for dataset in ("totaltext", "ctw1500"):
        dataset_rewrites = [row for row in rewrites if row.get("dataset") == dataset]
        dataset_rows, audit = _evaluate_dataset(
            dataset,
            dataset_rewrites,
            project_root=project_root,
            asset_root=asset_root,
            source_names=source_names,
            sample_id_adapter=args.sample_id_adapter,
        )
        rows.extend(dataset_rows)
        audits[dataset] = audit
        print(
            f"[done] {dataset}: rewrites={audit['held_out_rewrites']} rows={len(dataset_rows)}",
            flush=True,
        )

    _write_jsonl(output_dir / "predictions" / "held_out_rewrite_rows.jsonl", rows)
    _write_json(output_dir / "metrics" / "held_out_rewrite_summary.json", _summary(rows, source_names))
    _write_json(output_dir / "protocol" / "coverage_audit.json", audits)
    _write_json(
        output_dir / "manifest.json",
        {
            "experiment": "specification_conditioned_naturalized_evidence_v1",
            "description": "Held-out human-validated rewrites evaluated with fixed OCR candidates and saved VLM answers.",
            "paraphrase_source": str(paraphrase_source),
            "held_out_rewrites": len(rewrites),
            "fixed_sources": list(source_names),
            "new_vlm_inference": False,
            "new_ocr_inference": False,
            "sample_id_adapter": args.sample_id_adapter,
            "stored_task_label_used_for_inference": False,
            "policy_selection": "The main-protocol validation-frozen configuration is reused unchanged.",
            "structure_policy": final_structure_policy(),
            "uniform_lexical_control": "The same rewritten question, fixed answer, and OCR pool are used for every sample.",
        },
    )
    print(f"[complete] held_out_rows={len(rows)}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Evaluate specification-conditioned evidence selection on held-out naturalized rewrites."
    )
    parser.add_argument("--project_root", default=str(release_root))
    parser.add_argument(
        "--asset_root",
        default=str(release_root / "data" / "artifacts"),
    )
    parser.add_argument(
        "--paraphrase_source",
        default=str(release_root / "data" / "artifacts" / "controlled_rewrites" / "parser_rows.jsonl"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(release_root / "results" / "runs" / "controlled_rewrites"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=FIXED_VLM_SOURCES)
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
