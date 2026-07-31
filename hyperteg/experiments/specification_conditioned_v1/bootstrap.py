from __future__ import annotations

import argparse
import json
from pathlib import Path

from hyperteg.evaluation.reliability import clustered_paired_bootstrap

from .runtime import FIXED_VLM_SOURCES


def _value(metric: str):
    return lambda row, key: float(row[key]["metrics"][metric])


def run(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    report = {}
    for dataset in ("totaltext", "ctw1500"):
        for source in FIXED_VLM_SOURCES:
            subset = [row for row in rows if row["dataset"] == dataset and row["source"] == source]
            report[f"{dataset}|{source}"] = {
                "n": len(subset),
                "evidence_f1": clustered_paired_bootstrap(
                    subset, "uniform_lexical", "specification_conditioned",
                    value_fn=_value("evidence_f1"), iterations=args.iterations,
                ),
                "zerr": clustered_paired_bootstrap(
                    subset, "uniform_lexical", "specification_conditioned",
                    value_fn=_value("zero_evidence_recall_rate"), iterations=args.iterations,
                ),
            }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Image-clustered paired bootstrap for final EviSpec versus lexical matching.")
    parser.add_argument(
        "--input",
        default=str(release_root / "data" / "artifacts" / "main_test" / "test_rows.jsonl"),
    )
    parser.add_argument(
        "--output",
        default=str(release_root / "results" / "runs" / "image_clustered_bootstrap.json"),
    )
    parser.add_argument("--iterations", type=int, default=1000)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
