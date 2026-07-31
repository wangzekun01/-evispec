"""Verify that the final EviSpec run reproduces its frozen central aggregates.

The check intentionally uses only the frozen rounded values in the final output.
It is a regression guard for the fixed OCR pools, fixed VLM proposals, frozen
configuration, and deterministic image-disjoint protocol; it does not inspect
or use benchmark task labels during inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPECTED = {
    "totaltext|InternVL3-9B": ((0.3603, 0.6217), (0.6255, 0.3667)),
    "totaltext|Qwen2.5-VL-7B": ((0.3330, 0.6379), (0.6212, 0.3656)),
    "totaltext|Qwen2.5-VL-72B": ((0.3854, 0.5741), (0.6410, 0.3378)),
    "totaltext|Molmo-7B-O-0924": ((0.3302, 0.6519), (0.6206, 0.3720)),
    "totaltext|MiniCPM-V-4.6": ((0.3475, 0.6316), (0.6169, 0.3741)),
    "ctw1500|InternVL3-9B": ((0.4977, 0.4757), (0.7082, 0.2853)),
    "ctw1500|Qwen2.5-VL-7B": ((0.4868, 0.4746), (0.7059, 0.2797)),
    "ctw1500|Qwen2.5-VL-72B": ((0.5059, 0.4390), (0.7200, 0.2578)),
    "ctw1500|Molmo-7B-O-0924": ((0.4483, 0.5245), (0.7099, 0.2835)),
    "ctw1500|MiniCPM-V-4.6": ((0.5258, 0.4459), (0.7094, 0.2838)),
}


def _rounded_pair(summary: dict, method: str) -> tuple[float, float]:
    metrics = summary[method]
    return round(float(metrics["evidence_f1"]), 4), round(float(metrics["zero_evidence_recall_rate"]), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Table 3 aggregate metrics.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("outputs/evispec_structured_constraints_v1/metrics/test_summary.json"),
    )
    args = parser.parse_args()
    observed = json.loads(args.summary.read_text(encoding="utf-8"))
    failures: list[str] = []
    for key, (expected_lexical, expected_evispec) in EXPECTED.items():
        if key not in observed:
            failures.append(f"missing setting: {key}")
            continue
        actual_lexical = _rounded_pair(observed[key], "uniform_lexical")
        actual_evispec = _rounded_pair(observed[key], "specification_conditioned")
        if actual_lexical != expected_lexical:
            failures.append(f"{key} lexical {actual_lexical} != {expected_lexical}")
        if actual_evispec != expected_evispec:
            failures.append(f"{key} EviSpec {actual_evispec} != {expected_evispec}")
    extras = sorted(set(observed) - set(EXPECTED))
    if extras:
        failures.append("unexpected settings: " + ", ".join(extras))
    if failures:
        raise SystemExit("Final aggregate verification failed:\n- " + "\n- ".join(failures))
    print(f"Final EviSpec aggregates verified: {len(EXPECTED)} dataset--VLM settings match at four decimals.")


if __name__ == "__main__":
    main()
