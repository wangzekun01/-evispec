"""Reproduce EviSpec localization and acceptance metrics from fixed inputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import DATASETS, SOURCES, records
from .specification import normalize
from .verifier import similarity, verify

# The matched two-source comparison excludes eight questions with missing
# or misaligned external predictions. Full-split metrics use every question.
EXCLUDED_FROM_PAIRING = {
    "totaltext_test_noise_0_attribute_retrieval_0",
    "totaltext_test_noise_0_attribute_retrieval_1",
    "totaltext_test_noise_0_attribute_retrieval_2",
    "totaltext_test_noise_0_attribute_retrieval_3",
    "totaltext_test_noise_0_counting_0",
    "totaltext_test_noise_0_evidence_selection_0",
    "totaltext_test_noise_0_region_reading_0",
    "totaltext_test_noise_9_spatial_relation_9",
}


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b)) - intersection
    return intersection / union if union else 0.0


def localization(boxes, references):
    """Greedy one-to-one matching in selection order at IoU >= 0.5."""
    remaining = list(references)
    for box in boxes:
        if not remaining:
            break
        overlaps = [iou(box, ref) for ref in remaining]
        best = max(overlaps)
        if best >= 0.5:
            remaining.pop(overlaps.index(best))
    hits = len(references) - len(remaining)
    precision = hits / len(boxes) if boxes else 0.0
    recall = hits / len(references) if references else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return precision, recall, f1


def measure(row):
    answer, candidates = row["answer"], row["candidates"]
    result = verify(row["question"], answer, candidates)
    by_id = {c["id"]: c["bbox"] for c in candidates}
    boxes = [by_id[key] for key in result["selected_ids"]]
    p, r, f1 = localization(boxes, row["reference_boxes"])
    lexical = max(candidates, default=None, key=lambda c: similarity(answer, c["text"]))
    lex_boxes = [lexical["bbox"]] if lexical else []
    lex_f1 = localization(lex_boxes, row["reference_boxes"])[2]
    return {
        "image_id": row["image_id"], "sample_id": row["sample_id"],
        "source": row["source"], "stratum": row["stratum"],
        "precision": p, "recall": r, "f1": f1, "boxes": len(boxes),
        "zerr": bool(normalize(answer)) and r == 0, "lexical_f1": lex_f1,
        "exact_match": normalize(answer) == normalize(row["reference_answer"]),
        "accepted": result["state"] == "supported",
    }


def paired_interval(rows):
    """Resample images within a dataset, keeping all their proposals together."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_id"]].append(row["f1"] - row["lexical_f1"])
    clusters = np.array([(len(g), sum(g)) for _, g in sorted(groups.items())])
    indices = np.random.default_rng(20260721).integers(len(clusters), size=(1000, len(clusters)))
    draws = clusters[indices].sum(axis=1)
    return np.quantile(draws[:, 1] / draws[:, 0], [0.025, 0.975]).tolist()


def summarize(rows, *, paired=False):
    n = len(rows)
    if not n:
        raise ValueError("Empty evaluation group")
    keys = ("precision", "recall", "f1", "boxes", "zerr", "lexical_f1")
    means = {key: sum(row[key] for row in rows) / n for key in keys}
    accepted = sum(row["accepted"] for row in rows)
    correct = sum(row["exact_match"] for row in rows)
    retained = sum(row["accepted"] and row["exact_match"] for row in rows)
    negative = n - correct
    means.update(
        n=n, accepted=accepted, coverage=accepted / n,
        accepted_em=retained / accepted if accepted else None,
        em_retained=retained / correct if correct else None,
        false_accepts=accepted - retained, negatives=negative,
        far=(accepted - retained) / negative if negative else None,
        delta_f1=means["f1"] - means["lexical_f1"],
    )
    if paired:
        means["delta_f1_ci95"] = paired_interval(rows)
    return means


def evaluate(root, split):
    results, pooled = {}, []
    for dataset in DATASETS:
        rows = [measure(row) for row in records(root, dataset, split)]
        pooled.extend(rows)
        sources, strata = defaultdict(list), defaultdict(list)
        for row in rows:
            sources[row["source"]].append(row)
            strata[row["stratum"]].append(row)
        metrics = {
            "overall": summarize(rows),
            "by_source": {s: summarize(group, paired=True) for s, group in sources.items()},
            "by_stratum": {s: summarize(group) for s, group in strata.items()},
        }
        if split == "test":
            paired = [r for r in rows if r["source"] in SOURCES[:2]
                      and r["sample_id"] not in EXCLUDED_FROM_PAIRING]
            metrics["matched"] = {"both": summarize(paired)}
            for source in SOURCES[:2]:
                metrics["matched"][source] = summarize([r for r in paired if r["source"] == source])
        results[dataset] = metrics
        print(f"{split} {dataset}: {len(rows)} proposals, Evidence F1 {metrics['overall']['f1']:.4f}")
    results["overall"] = summarize(pooled)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--split", choices=("test", "validation", "rewrites", "all"), default="all")
    parser.add_argument("--output", type=Path, default=Path("results/runs/summary.json"))
    args = parser.parse_args()
    splits = ("test", "validation", "rewrites") if args.split == "all" else (args.split,)
    summary = {split: evaluate(args.asset_root, split) for split in splits}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
