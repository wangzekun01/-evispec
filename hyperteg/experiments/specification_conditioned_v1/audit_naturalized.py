from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from hyperteg.hypergraph.utils import normalize_text

from .specification import derive_specification


def _expected_operation(task_type: str) -> str:
    return {
        "spatial_relation": "anchor_relation_constraint",
        "counting": "set_constrained_selection",
        "evidence_selection": "group_constrained_selection",
    }.get(task_type, "lexical_compatibility")


def _observed_operation(specification) -> str:
    if specification.relation_required:
        return "anchor_relation_constraint"
    if specification.set_required:
        return "set_constrained_selection"
    if specification.group_required:
        return "group_constrained_selection"
    return "lexical_compatibility"


def run(args: argparse.Namespace) -> None:
    source = Path(args.source)
    rows = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("parser_variant") != "final_parser" or row.get("split") != "test":
                continue
            specification = derive_specification(str(row["natural_paraphrase"]), k_max=args.k_max)
            expected = _expected_operation(str(row["task_type"]))
            observed = _observed_operation(specification)
            expected_relation = row.get("expected_relation")
            expected_anchor = normalize_text(str(row.get("expected_anchor") or ""))
            relation_correct = specification.relation == expected_relation if expected_relation else None
            anchor_correct = normalize_text(specification.anchor or "") == expected_anchor if expected_anchor else None
            rows.append(
                {
                    "ood_id": row["ood_id"],
                    "task_type": row["task_type"],
                    "natural_paraphrase": row["natural_paraphrase"],
                    "expected_operation": expected,
                    "observed_operation": observed,
                    "operation_correct": observed == expected,
                    "relation_correct": relation_correct,
                    "anchor_correct": anchor_correct,
                    "specification": specification.to_dict(),
                }
            )
    operation = sum(bool(row["operation_correct"]) for row in rows) / len(rows) if rows else 0.0
    relation_rows = [row for row in rows if row["relation_correct"] is not None]
    anchor_rows = [row for row in rows if row["anchor_correct"] is not None]
    summary = {
        "source": str(source),
        "scope": "final_parser held-out naturalized questions only",
        "n": len(rows),
        "verification_operation_agreement": operation,
        "relation_agreement_on_applicable": sum(bool(row["relation_correct"]) for row in relation_rows) / len(relation_rows) if relation_rows else None,
        "anchor_agreement_on_applicable": sum(bool(row["anchor_correct"]) for row in anchor_rows) / len(anchor_rows) if anchor_rows else None,
        "expected_operation_counts": dict(Counter(row["expected_operation"] for row in rows)),
        "observed_operation_counts": dict(Counter(row["observed_operation"] for row in rows)),
        "mismatches": [row for row in rows if not row["operation_correct"]],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "mismatches"}, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Audit specification activation on held-out naturalized queries.")
    parser.add_argument(
        "--source",
        default=str(release_root / "data" / "artifacts" / "controlled_rewrites" / "parser_rows.jsonl"),
    )
    parser.add_argument(
        "--output",
        default=str(release_root / "results" / "runs" / "naturalized_operation_audit.json"),
    )
    parser.add_argument("--k_max", type=int, default=20)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
