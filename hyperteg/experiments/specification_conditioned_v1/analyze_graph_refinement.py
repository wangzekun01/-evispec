"""Bootstrap and report graph refinements over the minimal specification policy."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .evaluate_graph_refinement import (
    ATTRIBUTE_GRAPH,
    FULL_GRAPH_REFINED,
    METHODS,
    MINIMAL_SPECIFICATION,
    RELATION_GRAPH,
    SET_GRAPH,
    _write_json,
)
from .runtime import FIXED_VLM_SOURCES


METRICS = ("evidence_f1", "zerr")
COMPONENTS = (ATTRIBUTE_GRAPH, SET_GRAPH, RELATION_GRAPH, FULL_GRAPH_REFINED)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _paired_cluster_bootstrap(
    rows: list[dict[str, Any]],
    comparison: str,
    metric: str,
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    by_image: dict[str, list[float]] = defaultdict(list)
    baseline_values = []
    comparison_values = []
    for row in rows:
        methods = row["methods"]
        baseline = float(methods[MINIMAL_SPECIFICATION][metric])
        candidate = float(methods[comparison][metric])
        baseline_values.append(baseline)
        comparison_values.append(candidate)
        by_image[str(row["image_id"])].append(candidate - baseline)
    if not by_image:
        return {
            "baseline": MINIMAL_SPECIFICATION,
            "comparison": comparison,
            "row_count": 0,
            "cluster_count": 0,
            "mean_delta": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "iterations": iterations,
        }
    image_ids = sorted(by_image)
    sums = [sum(by_image[image_id]) for image_id in image_ids]
    counts = [len(by_image[image_id]) for image_id in image_ids]
    observed = sum(sums) / sum(counts)
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        indices = [rng.randrange(len(image_ids)) for _ in image_ids]
        denominator = sum(counts[index] for index in indices)
        samples.append(sum(sums[index] for index in indices) / denominator if denominator else 0.0)
    samples.sort()
    return {
        "baseline": MINIMAL_SPECIFICATION,
        "comparison": comparison,
        "baseline_mean": sum(baseline_values) / len(baseline_values),
        "comparison_mean": sum(comparison_values) / len(comparison_values),
        "mean_delta": observed,
        "lower": samples[round((iterations - 1) * 0.025)],
        "upper": samples[round((iterations - 1) * 0.975)],
        "confidence": 0.95,
        "iterations": iterations,
        "row_count": sum(counts),
        "cluster_count": len(image_ids),
    }


def _report(rows: list[dict[str, Any]], *, iterations: int) -> dict[str, Any]:
    output = {}
    for dataset in ("totaltext", "ctw1500"):
        for source in FIXED_VLM_SOURCES:
            setting_rows = [row for row in rows if row["dataset"] == dataset and row["source"] == source]
            scopes = ["overall", *sorted({row["reported_query_stratum"] for row in setting_rows})]
            output[f"{dataset}|{source}"] = {}
            for scope in scopes:
                scoped = setting_rows if scope == "overall" else [
                    row for row in setting_rows if row["reported_query_stratum"] == scope
                ]
                output[f"{dataset}|{source}"][scope] = {
                    component: {
                        metric: _paired_cluster_bootstrap(
                            scoped,
                            component,
                            metric,
                            iterations=iterations,
                            seed=20260730,
                        )
                        for metric in METRICS
                    }
                    for component in COMPONENTS
                }
    return output


def _range(values: list[float]) -> list[float]:
    return [min(values), max(values)] if values else [0.0, 0.0]


def _key_findings(main: dict[str, Any], rewrites: dict[str, Any] | None) -> dict[str, Any]:
    scopes = ("overall", "attribute_retrieval", "counting", "spatial_relation", "evidence_selection", "region_reading")
    findings: dict[str, Any] = {}
    for scope in scopes:
        scope_report = {}
        for component in COMPONENTS:
            entries = [setting[scope][component] for setting in main.values() if scope in setting]
            f1 = [float(entry["evidence_f1"]["mean_delta"]) for entry in entries]
            zerr = [float(entry["zerr"]["mean_delta"]) for entry in entries]
            scope_report[component] = {
                "f1_delta_range": _range(f1),
                "zerr_delta_range": _range(zerr),
                "f1_significant_positive_count": sum(float(entry["evidence_f1"]["lower"]) > 0.0 for entry in entries),
                "zerr_significant_reduction_count": sum(float(entry["zerr"]["upper"]) < 0.0 for entry in entries),
                "settings": len(entries),
            }
        findings[scope] = scope_report
    if rewrites:
        entries = [setting["overall"][FULL_GRAPH_REFINED] for setting in rewrites.values()]
        findings["held_out_rewrites"] = {
            "f1_delta_range": _range([float(entry["evidence_f1"]["mean_delta"]) for entry in entries]),
            "zerr_delta_range": _range([float(entry["zerr"]["mean_delta"]) for entry in entries]),
            "f1_significant_positive_count": sum(float(entry["evidence_f1"]["lower"]) > 0.0 for entry in entries),
            "zerr_significant_reduction_count": sum(float(entry["zerr"]["upper"]) < 0.0 for entry in entries),
            "settings": len(entries),
        }
    return findings


def _fmt_range(values: list[float]) -> str:
    return f"{values[0]:+.6f} to {values[1]:+.6f}"


def _markdown(findings: dict[str, Any], policy: dict[str, Any]) -> str:
    lines = [
        "# Graph Refinement over the Minimal Specification Framework",
        "",
        "The minimal framework is the fixed reference policy. All refinements were selected on the image-disjoint validation split and then frozen for the five-source test and controlled rewrites.",
        "",
        "## Validation-selected policy",
        "",
        f"- Relation feature order: `{policy['relation_feature_order']}`",
        f"- Relation weights: `{policy['relation_weights']}`",
        f"- Attribute constraints: `{policy['enabled_attribute_constraints']}`",
        f"- Set predicates: `{policy['enabled_set_predicates']}`",
        f"- Empty predicate fallback: `{policy['empty_set_fallback']}`",
        "",
        "## Fixed-test deltas relative to the minimal framework",
        "",
        "| Scope | Component | Evidence F1 delta range | ZERR delta range | Significant F1 gains | Significant ZERR reductions |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for scope in ("overall", "attribute_retrieval", "counting", "spatial_relation"):
        for component in COMPONENTS:
            value = findings[scope][component]
            lines.append(
                f"| {scope} | {component} | {_fmt_range(value['f1_delta_range'])} | {_fmt_range(value['zerr_delta_range'])} | "
                f"{value['f1_significant_positive_count']}/{value['settings']} | "
                f"{value['zerr_significant_reduction_count']}/{value['settings']} |"
            )
    if "held_out_rewrites" in findings:
        value = findings["held_out_rewrites"]
        lines.extend(
            [
                "",
                "## Controlled rewrites",
                "",
                f"Full refinement F1 delta: {_fmt_range(value['f1_delta_range'])}; ZERR delta: {_fmt_range(value['zerr_delta_range'])}. "
                f"Significant F1 gains: {value['f1_significant_positive_count']}/{value['settings']}.",
            ]
        )
    lines.extend(
        [
            "",
            "## Protocol audit",
            "",
            "No VLM or OCR inference was rerun. No candidate-level evidence model was trained. Stored benchmark task labels were used only to stratify the report.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir / "metrics"
    main_rows = _read_jsonl(input_dir / "predictions" / "test_rows.jsonl")
    main = _report(main_rows, iterations=args.iterations)
    _write_json(output_dir / "image_clustered_bootstrap.json", main)

    rewrites = None
    rewrite_path = input_dir / "predictions" / "held_out_rewrite_rows.jsonl"
    if rewrite_path.exists():
        rewrite_rows = _read_jsonl(rewrite_path)
        rewrites = _report(rewrite_rows, iterations=args.iterations)
        _write_json(output_dir / "held_out_rewrite_image_clustered_bootstrap.json", rewrites)

    findings = _key_findings(main, rewrites)
    _write_json(output_dir / "key_findings.json", findings)
    policy_payload = json.loads((input_dir / "protocol" / "validation_policy.json").read_text(encoding="utf-8"))
    report = _markdown(findings, policy_payload["policy"])
    (input_dir / "experiment_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(findings, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Analyze graph refinements over the minimal specification framework.")
    parser.add_argument(
        "--input_dir",
        default=str(release_root / "results" / "runs" / "graph_refinement"),
    )
    parser.add_argument("--output_dir")
    parser.add_argument("--iterations", type=int, default=1000)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
