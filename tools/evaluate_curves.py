"""Recompute Figure 5 risk curves and pointwise image-bootstrap intervals."""

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, SOURCES, records
from evispec.evaluate import localization
from evispec.specification import normalize
from evispec.verifier import similarity, verify

COVERAGE = tuple(i / 20 for i in range(1, 21))
METRICS = ("answer_error_risk", "zero_evidence_recall")


def collect(root, dataset):
    """Score every test proposal for the two sources, before acceptance gates."""
    groups = defaultdict(list)
    for row in records(root, dataset, "test"):
        if row["source"] not in SOURCES[:2]:
            continue
        answer, pool = row["answer"], row["candidates"]
        em_error = normalize(answer) != normalize(row["reference_answer"])
        by_id = {node["id"]: node["bbox"] for node in pool}
        selection = verify(row["question"], answer, pool)
        best = max(pool, key=lambda n: similarity(answer, n["text"]), default=None)
        score = similarity(answer, best["text"]) if best and normalize(answer) else 0.0
        for method, value, ids in (
            ("Lexical", score, [best["id"]] if best else []),
            ("EviSpec", selection["score"], selection["selected_ids"]),
        ):
            boxes = [by_id[key] for key in ids]
            recall = localization(boxes, row["reference_boxes"])[1]
            zerr = bool(normalize(answer)) and recall == 0
            groups[row["source"], method].append((row["image_id"], value, em_error, zerr))
    return groups


def curve(scores, errors, indices):
    # Ties retain input order, including the sampled image order in each draw.
    ranked = indices[np.argsort(-scores[indices], kind="stable")]
    counts = np.array([math.ceil(c * len(ranked)) for c in COVERAGE])
    sums = np.cumsum(errors[ranked], axis=0)
    return counts, sums[counts - 1] / counts[:, None]


def estimate(rows, iterations):
    scores = np.array([row[1] for row in rows])
    errors = np.array([row[2:] for row in rows], dtype=np.int64)
    counts, observed = curve(scores, errors, np.arange(len(rows)))
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row[0]].append(index)
    images = [np.array(groups[key]) for key in sorted(groups)]
    # Shared datasets use the same image draws across sources and methods.
    rng = random.Random(20260721)
    draws = np.empty((iterations, len(COVERAGE), len(METRICS)))
    for i in range(iterations):
        indices = np.concatenate([images[rng.randrange(len(images))] for _ in images])
        _, draws[i] = curve(scores, errors, indices)
    draws.sort(axis=0)
    lower, upper = (draws[round((iterations - 1) * p)] for p in (0.025, 0.975))
    for i, coverage in enumerate(COVERAGE):
        point = {"coverage": coverage, "accepted_count": counts[i]}
        for j, metric in enumerate(METRICS):
            point[metric] = observed[i, j]
            point[metric + "_lower"] = lower[i, j]
            point[metric + "_upper"] = upper[i, j]
        point.update(bootstrap_iterations=iterations, image_cluster_count=len(images))
        yield point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/curves.csv"))
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    points = []
    for dataset in sorted(DATASETS):
        groups = collect(args.data_root / "artifacts", dataset)
        for source in SOURCES[:2]:
            for method in ("Lexical", "EviSpec"):
                for point in estimate(groups[source, method], args.iterations):
                    points.append(dict(dataset=dataset, vlm=source, method=method, **point))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    print(f"Selective verification curves saved to {args.output}")


if __name__ == "__main__":
    main()
