"""Compare external OCR selections with EviSpec under the Table 3 protocol.

Supply CSV or CSV.GZ with dataset,source,sample_id,verifier,selected_ids.
Use the fixed-answer sample IDs and space-separated Bridging OCR IDs in
selection order. Keep an empty selected_ids field for a failed prediction.
Each included verifier must cover its complete source block for that dataset.
"""

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, SOURCES, records
from evispec.evaluate import EXCLUDED_FROM_PAIRING, localization
from evispec.specification import normalize
from evispec.verifier import verify

I, Q = SOURCES[:2]
BLOCKS = {"I": (I,), "Q": (Q,), "I+Q": (I, Q)}
RECIPROCAL = {I: "Q", Q: "I", "GLM-4.1V-9B-Thinking": "I"}
FIELDS = ("precision", "recall", "f1", "zerr", "mean_boxes")


def read_selections(path, dataset):
    """Ignore precomputed scores and EviSpec rows. Recompute them from inputs."""
    selections = defaultdict(dict)
    methods = {}
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"dataset", "source", "sample_id", "verifier", "selected_ids"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError(f"Required columns: {sorted(required)}")
        for row in rows:
            if row["dataset"] not in DATASETS:
                raise ValueError(f"Unknown dataset at line {rows.line_num}")
            if row["dataset"] != dataset or row["verifier"] == "EviSpec":
                continue
            src, sid, method = row["source"], row["sample_id"], row["verifier"]
            if not method or not sid or row["selected_ids"] is None:
                raise ValueError(f"Missing field at line {rows.line_num}")
            if sid in EXCLUDED_FROM_PAIRING:
                continue
            block = RECIPROCAL.get(method, "I+Q")
            if src not in BLOCKS[block] or method in selections[src, sid]:
                raise ValueError(f"Wrong source or duplicate selection at line {rows.line_num}")
            methods[method] = block
            selections[src, sid][method] = row["selected_ids"]
    return selections, methods


def score(row, boxes, ids):
    if len(ids) != len(set(ids)) or not all(i in boxes for i in ids):
        raise ValueError(f"Invalid OCR selection for {row['sample_id']}: {ids}")
    p, r, f1 = localization([boxes[i] for i in ids], row["reference_boxes"])
    zerr = bool(normalize(row["answer"])) and r == 0
    return p, r, f1, zerr, len(ids)


def paired(keys, images, baseline, evispec):
    """Bootstrap matched images, preserving both answer sources when pooled."""
    index = {image: i for i, image in enumerate(images)}
    clusters = [index[k[2]] for k in keys]
    gains = [evispec[k][2] - baseline[k][2] for k in keys]
    totals = np.bincount(clusters, weights=gains)
    n = len(images)
    draws = np.random.RandomState(20260721).randint(n, size=(1000, n))
    means = totals[draws].sum(axis=1) / np.bincount(clusters)[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(delta_f1=totals.sum() / len(keys), lower95=low, upper95=high)


def evaluate(root, path, dataset):
    selections, methods = read_selections(path, dataset)
    if not methods:
        return []
    blocks = sorted(set(methods.values()))
    scores = defaultdict(dict)
    for row in records(root, dataset, "test"):
        src, sid = row["source"], row["sample_id"]
        active = [block for block in blocks if src in BLOCKS[block]]
        if not active or sid in EXCLUDED_FROM_PAIRING:
            continue
        key = src, sid, row["image_id"]
        boxes = {node["id"]: node["bbox"] for node in row["candidates"]}
        out = verify(row["question"], row["answer"], row["candidates"])
        ev = score(row, boxes, out["selected_ids"])
        for block in active:
            scores[block, "EviSpec"][key] = ev
        for method, ids in selections.pop((src, sid), {}).items():
            scores[methods[method], method][key] = score(row, boxes, ids.split())
    if selections:
        raise ValueError(f"Unknown proposal in {dataset}: {next(iter(selections))}")
    result = []
    for block in blocks:
        ev = scores[block, "EviSpec"]
        keys = sorted(ev)
        images = sorted({k[2] for k in keys})
        external = sorted(m for m, b in methods.items() if b == block)
        for method in external + ["EviSpec"]:
            data = scores[block, method]
            if not data or data.keys() != ev.keys():
                raise ValueError(f"Incomplete {dataset} {block} block for {method}: "
                                 f"{len(data)} of {len(ev)} proposals")
            metrics = dict(dataset=dataset, block=block, verifier=method,
                           proposals=len(data), images=len(images))
            metrics.update(zip(FIELDS, np.mean(list(data.values()), axis=0)))
            if method != "EviSpec":
                metrics.update(paired(keys, images, data, ev))
            result.append(metrics)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selections", type=Path, required=True, help="External selections CSV or CSV.GZ")
    cli.add_argument("--asset-root", type=Path, default=Path("data/artifacts"))
    cli.add_argument("--output", type=Path, default=Path("results/external.json"))
    args = cli.parse_args()
    results = [row for d in DATASETS for row in evaluate(args.asset_root, args.selections, d)]
    if not results:
        cli.error("No external selections found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(results)} comparison rows to {args.output}")


if __name__ == "__main__":
    main()
