"""Recompute validation controls for Tables 6 and 8 from the OCR inputs."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, SOURCES, records
from evispec.evaluate import localization
from evispec.verifier import similarity, verify


def load_scores(path):
    scores = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            image = (row["dataset"], row["image_id"])
            key = row["instance_id"]
            value = float(row["native_instance_score"])
            if key in scores[image] or not 0 <= value <= 1:
                raise ValueError(f"Invalid confidence for {image}, {key}")
            scores[image][key] = value
    return scores


def score_proposal(row, scores):
    """Use native scores only for the confidence and singleton controls."""
    candidates = row["candidates"]
    lookup = {node["id"]: node for node in candidates}
    if scores.keys() != lookup.keys():
        raise ValueError(f"Confidence IDs differ from OCR IDs for {row['sample_id']}")
    selected = verify(row["question"], row["answer"], candidates)["selected_ids"]

    def f1(ids):
        boxes = [lookup[key]["bbox"] for key in ids]
        return localization(boxes, row["reference_boxes"])[2]

    def top(ids, key):
        # max retains the first item in OCR order for exact ties.
        return [max(ids, key=key)] if ids else []

    if row["stratum"] == "counting":
        # Keep the highest-confidence member of the full selection for
        # singleton-only. Removing the predicate keeps the same 20-item cap.
        controls = {
            "singleton_only": top(selected, scores.__getitem__),
            "without_membership": list(lookup)[:20],
        }
    else:
        controls = {
            "ocr_confidence_only": top(lookup, scores.__getitem__),
            "answer_matching_only": top(
                lookup, lambda key: similarity(row["answer"], lookup[key]["text"])
            ),
        }
    controls["evispec"] = selected
    return {name: f1(ids) for name, ids in controls.items()}


def evaluate(data_root):
    scores = load_scores(data_root / "derived/bridging/validation_confidence.csv")
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for dataset in DATASETS:
        for row in records(data_root / "artifacts", dataset, "validation"):
            if row["stratum"] == "region_reading":
                continue
            image = (dataset, row["image_id"])
            seen.add(image)
            values = score_proposal(row, scores.get(image, {}))
            groups[dataset, row["stratum"]][row["source"]].append(values)
    if scores.keys() - seen:
        raise ValueError("Unexpected images in validation confidence file")

    tables = {"table6": {}, "table8": {}}
    for (dataset, stratum), by_source in sorted(groups.items()):
        if set(by_source) != set(SOURCES[:2]):
            raise ValueError(f"Missing validation source for {dataset}, {stratum}")
        # Average within each source before taking the two-source mean.
        methods = by_source[SOURCES[0]][0].keys()
        metrics = {
            name: mean(mean(row[name] for row in rows) for rows in by_source.values())
            for name in methods
        }
        table = "table8" if stratum == "counting" else "table6"
        tables[table].setdefault(dataset, {})[stratum] = {
            "proposals": sum(map(len, by_source.values())),
            "evidence_f1": metrics,
        }
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/controls.json"))
    args = parser.parse_args()
    tables = evaluate(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")
    print(f"Validation controls saved to {args.output}")


if __name__ == "__main__":
    main()
