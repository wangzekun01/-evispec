"""Recompute the answer and reference-region distributions in Figure 3.

Keys in panel (a) combine full or incomplete reference availability with
normalized answer exact match (em) or disagreement (non_em). Panel (b)
uses one observation per reference region per test question.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, SOURCES, _aligned, _candidate, _index, _questions, _xyxy
from evispec.evaluate import iou
from evispec.specification import normalize
from evispec.verifier import similarity


def region_status(reference, candidates):
    """A single OCR candidate must pass both the overlap and reading checks."""
    box = _xyxy(reference["bbox"])
    overlap = text_match = False
    for node in candidates:
        located = iou(box, node["bbox"]) >= 0.5
        matched = similarity(node["text"], reference["text"]) >= 0.8
        if located and matched:
            return "available"
        overlap |= located
        text_match |= matched
    if overlap:
        return "recognition_error"
    return "localization_error" if text_match else "absent"


def distribution(counts):
    total = sum(counts.values())
    return {
        key: {"count": count, "total": total, "fraction": count / total}
        for key, count in counts.items()
    }


def evaluate_dataset(root, dataset):
    samples = _index(root / "benchmarks" / dataset / "benchmark.json", dataset)
    ocr = _aligned(root / "ocr/bridging" / f"{dataset}.json", samples, "evidence", dataset)
    answers = {
        s: _aligned(root / "answers" / s / f"{dataset}.json", samples, "answer")
        for s in SOURCES[:2]
    }
    regions = Counter()
    proposals = {s: Counter() for s in answers}
    # Count each reference once per question, independently of the answer source.
    for sid, _ in _questions(root, dataset, "test", samples):
        sample = samples[sid]
        candidates = [_candidate(node) for node in ocr[sid]]
        labels = [region_status(ref, candidates) for ref in sample["evidence"]]
        regions.update(labels)
        full = bool(labels) and all(label == "available" for label in labels)
        availability = "full" if full else "incomplete"
        reference = normalize(str(sample["answer"]))
        for source, predictions in answers.items():
            matched = normalize(str(predictions[sid])) == reference
            proposals[source][availability + ("_em" if matched else "_non_em")] += 1
    return {
        "answer_availability": {s: distribution(rows) for s, rows in proposals.items()},
        "region_status": distribution(regions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/availability.json"))
    args = parser.parse_args()
    values = {d: evaluate_dataset(args.data_root / "artifacts", d) for d in DATASETS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(f"Reference availability saved to {args.output}")


if __name__ == "__main__":
    main()
