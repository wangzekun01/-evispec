"""Evaluate human sufficiency (Table 11) and DeepSolo using the v2 inputs."""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, SOURCES, _candidate, records
from evispec.evaluate import localization
from evispec.verifier import similarity, verify

SEED = 20260721
THRESHOLD = 0.80


def key(row):
    return row["dataset"], row["sample_id"], row["source"]


def read_judgments(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cells = Counter((r["dataset"], r["group"], r["source"]) for r in rows)
    expected = {(d, g, s): 20 for d in DATASETS for g in ("single", "counting") for s in SOURCES}
    if cells != expected or len({key(r)[:2] for r in rows}) != len(rows):
        raise ValueError("Expected 20 distinct questions per dataset, group and source")
    for r in rows:
        a, b = r["judgment_1"], r["judgment_2"]
        if not {a, b} <= {"yes", "no", "uncertain"}:
            raise ValueError(f"Invalid judgment for {key(r)}")
        needs_review = a != b or a == "uncertain"
        final = r["adjudication"] if needs_review else a
        if (bool(r["adjudication"]) != needs_review or final not in {"yes", "no"}
                or final != r["sufficient"]):
            raise ValueError(f"Inconsistent adjudication for {key(r)}")
    return rows


def human_decision(row, label):
    if row["image_id"] != label["image_id"] or row["stratum"] != label["stratum"]:
        raise ValueError(f"Question metadata mismatch for {key(row)}")
    out = verify(row["question"], row["answer"], row["candidates"], threshold=THRESHOLD)
    counting = out["specification"]["requirement"] == "counting"
    if counting != (label["group"] == "counting"):
        raise ValueError(f"Counting branch mismatch for {key(row)}")
    label["accepted"] = out["state"] == "supported"
    if counting:
        feasible = out["state"] in {"supported", "answer_evidence_mismatch"}
        label["soft_count_accepted"] = feasible and out["score"] >= THRESHOLD


def confusion(rows, field):
    c = Counter((r["sufficient"] == "yes", r[field]) for r in rows)
    tp, fp = c[True, True], c[False, True]
    tn, fn = c[False, False], c[True, False]
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn), far=fp / (fp + tn))


def far_interval(rows):
    """Paired bootstrap of soft minus exact FAR, using image order in the CSV."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["dataset"]][r["image_id"]].append(r)
    strata = []
    for images in groups.values():
        blocks = []
        for image in images.values():
            neg = [r for r in image if r["sufficient"] == "no"]
            delta = sum(r["soft_count_accepted"] - r["accepted"] for r in neg)
            blocks.append((delta, len(neg)))
        strata.append(blocks)
    rng = random.Random(SEED)
    draws = []
    for _ in range(1000):
        sample = [item for blocks in strata for item in rng.choices(blocks, k=len(blocks))]
        draws.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    # The study used ranks 25 and 975 (zero-based) on exact minus soft.
    draws.sort(reverse=True)
    return [draws[975], draws[25]]


def human_metrics(rows):
    n = len(rows)
    a, b = (Counter(r[field] for r in rows) for field in ("judgment_1", "judgment_2"))
    chance = sum(a[k] * b[k] for k in a) / n**2
    agree = sum(r["judgment_1"] == r["judgment_2"] for r in rows)
    result = dict(n=n, agreements=agree, kappa=(agree / n - chance) / (1 - chance))
    single = [r for r in rows if r["group"] == "single"]
    counts = [r for r in rows if r["group"] == "counting"]
    result["single/accepted"] = confusion(single, "accepted")
    result["counting/accepted"] = confusion(counts, "accepted")
    result["counting/soft_count_accepted"] = confusion(counts, "soft_count_accepted")
    result["literal_false_rejections"] = sum(
        r["stratum"] == "evidence_selection" and not r["accepted"] and r["sufficient"] == "yes"
        for r in single
    )
    result["counting_far_reduction_ci95"] = far_interval(counts)
    return result


def deep_scores(row, nodes):
    answer = row["answer"]
    out = verify(row["question"], answer, nodes)
    boxes = {node["id"]: node["bbox"] for node in nodes}
    chosen = [boxes[i] for i in out["selected_ids"]]
    # DeepSolo provides native confidence to break ties at identical similarity.
    best = max(nodes, default=None, key=lambda x: (similarity(answer, x["text"]),
                                                   x.get("confidence", 0.0)))
    lexical = [best["bbox"]] if best else []
    refs = row["reference_boxes"]
    return localization(chosen, refs)[2], localization(lexical, refs)[2]


def deep_metrics(data):
    """Average per proposal and bootstrap the paired gain by image within dataset."""
    values = np.array([scores for images in data.values() for rows in images.values()
                       for scores in rows])
    rng = np.random.default_rng(SEED)
    draws = np.zeros((1000, 2))
    for _, images in sorted(data.items()):
        blocks = np.array([(sum(e - l for e, l in rows), len(rows))
                           for _, rows in sorted(images.items())])
        draws += blocks[rng.integers(len(blocks), size=(1000, len(blocks)))].sum(axis=1)
    ev, lex = values.T
    return dict(n=len(ev), evispec=ev.mean(), lexical=lex.mean(), delta=(ev - lex).mean(),
                delta_ci95=np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist())


def evaluate(root):
    derived = root / "derived"
    labels = read_judgments(derived / "human" / "sufficiency.csv")
    pending = {key(r): r for r in labels}
    data = {}
    for dataset in DATASETS:
        with (derived / "deepsolo" / (dataset + ".json")).open(encoding="utf-8") as stream:
            pools = json.load(stream)
        images = data[dataset] = defaultdict(list)
        seen = Counter()
        for row in records(root / "artifacts", dataset, "test"):
            if key(row) in pending:
                human_decision(row, pending.pop(key(row)))
            if row["source"] in SOURCES[:2]:
                sid = row["sample_id"]
                nodes = [_candidate(c) for c in pools[sid]]
                images[row["image_id"]].append(deep_scores(row, nodes))
                seen[sid] += 1
        if seen.keys() != pools.keys() or set(seen.values()) != {2}:
            raise ValueError(f"DeepSolo test IDs differ for {dataset}")
    if pending:
        raise ValueError(f"Unmatched human judgments: {len(pending)}")
    deep = {d: deep_metrics({d: data[d]}) for d in DATASETS}
    deep["pooled"] = deep_metrics(data)
    return {"table11": human_metrics(labels), "deepsolo": deep}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root", type=Path, default=Path("data"))
    cli.add_argument("--output", type=Path, default=Path("results/additional.json"))
    args = cli.parse_args()
    result = evaluate(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
