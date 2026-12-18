"""Recompute spatial ranking, count agreement and verification decisions."""

import argparse
import json
import sys
from collections import defaultdict
from math import hypot
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, SOURCES, records
from evispec.evaluate import EXCLUDED_FROM_PAIRING, localization as match_boxes
from evispec.specification import interpret, normalize, normalize_ocr, parse_count
from evispec.verifier import _regions, similarity, verify

SEED = 20260721
TAU = 0.80


def control_pair(candidates, spec, answer):
    """Spatial control with target-answer agreement as a fourth term."""
    nodes = _regions(candidates)
    pairs = []
    for anchor in nodes:
        ax, ay = anchor.center
        for target in nodes:
            tx, ty = target.center
            dx, dy = tx - ax, ty - ay
            margin = {"right": dx, "left": -dx, "above": -dy, "below": dy}[spec.relation]
            if margin > 0:
                dist = hypot(dx, dy)
                pairs.append((anchor, target, min(1.0, margin / max(1.0, dist)), dist))
    farthest = max(pair[3] for pair in pairs)

    def key(pair):
        anchor, target, direction, dist = pair
        return (similarity(answer, target.text) + similarity(spec.anchor, anchor.text)
                + direction + (1 - dist / farthest)) / 4

    anchor, target, direction, _ = max(pairs, key=key)
    consistency = similarity(answer, target.text) if normalize_ocr(answer) else 0.0
    score = (consistency + direction * similarity(spec.anchor, anchor.text)) / 2
    return [target.bbox], score


def measure(row):
    nodes, answer = row["candidates"], row["answer"]
    spec = interpret(row["question"])
    result = verify(row["question"], answer, nodes, threshold=TAU)
    boxes = {n["id"]: n["bbox"] for n in nodes}
    selected = [boxes[i] for i in result["selected_ids"]]
    refs = row["reference_boxes"]
    feasible = result["state"] in {"supported", "answer_evidence_mismatch"}
    data = {field: row[field] for field in ("dataset", "image_id", "stratum", "source")}
    data.update(em=int(normalize(answer) == normalize(row["reference_answer"])),
                branch=spec.requirement, feasible=int(feasible),
                matched=int(row["source"] in SOURCES[:2] and row["sample_id"] not in EXCLUDED_FROM_PAIRING))
    if spec.requirement == "counting":
        data.update(parsed_count=parse_count(answer), reference_count=int(row["reference_answer"]))
    if "rewrite_id" in row:
        data["rewrite_id"] = row["rewrite_id"]
    best = max(nodes, key=lambda n: similarity(answer, n["text"]), default=None)
    data["lexical_f1"] = match_boxes([best["bbox"]] if best else [], refs)[2]
    for name in ("independent", "conditioned"):
        chosen, score = selected, result["score"]
        if name == "conditioned" and spec.requirement == "spatial_relation" and result["anchor_id"] is not None:
            chosen, score = control_pair(nodes, spec, answer)
        _, recall, f1 = match_boxes(chosen, refs)
        data[name + "_recall"] = recall
        data[name + "_f1"] = f1
        data[name + "_zerr"] = int(bool(normalize(answer)) and not recall)
        data[name + "_score"] = score
        soft = feasible and score >= TAU
        exact = feasible and data["parsed_count"] == len(chosen) if spec.requirement == "counting" else soft
        data[name + "_soft"] = soft
        data[name + "_exact"] = exact
    if data["independent_exact"] != (result["state"] == "supported"):
        raise ValueError("Decision mismatch for " + row["sample_id"])
    return data


def load(root, split):
    return [measure(row) for ds in DATASETS for row in records(root / "artifacts", ds, split)]


def group(data, *cols):
    result = defaultdict(list)
    for r in data:
        result['/'.join(r[k] for k in cols)].append(r)
    return result


def col(data, name):
    return np.fromiter((float(r[name]) for r in data), dtype=float)


def accepted(data, method='independent', rule='exact'):
    key = method + '_' + rule
    return np.array([r[key] for r in data])


def interval(data, diffs, denom=None):
    """Paired bootstrap of a ratio of sums, stratified by dataset."""
    grouped = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
    for i, r in enumerate(data):
        stats = grouped[r['dataset']][r['image_id']]
        stats[0] += diffs[i]
        stats[1] += 1 if denom is None else denom[i]
    draws = np.zeros((1000, 2))
    rng = np.random.default_rng(SEED)
    for _, images in sorted(grouped.items()):
        a = np.array([stats for _, stats in sorted(images.items())])
        draws += a[rng.integers(len(a), size=(1000, len(a)))].sum(1)
    return np.quantile(draws[:, 0] / draws[:, 1], [.025, .975]).tolist()


def localization(data, ref='lexical', ci=True):
    ev = col(data, 'independent_f1')
    alt = col(data, ref + '_f1')
    result = dict(n=len(data), evispec=ev.mean(), delta=(ev - alt).mean())
    result[ref] = alt.mean()
    if ci:
        result['delta_ci95'] = interval(data, ev - alt)
    return result


def decisions(data, method, rule):
    keep = accepted(data, method, rule)
    em = col(data, 'em').astype(bool)
    if not keep.any() or not em.any() or em.all():
        raise ValueError("Undefined conditional rate")
    return dict(n=len(data), f1=col(data, method + '_f1').mean(),
                zerr=col(data, method + '_zerr').mean(),
                accepted=int(keep.sum()), coverage=keep.mean(),
                negatives=int((~em).sum()), false_accepts=int(keep[~em].sum()),
                far=keep[~em].mean(), em_retained=keep[em].mean(), accepted_em=em[keep].mean())


def spatial_matched(spatial):
    k = int(accepted(spatial).sum())
    valid = [r for r in spatial if r['feasible'] == 1]
    results = {}
    for method in ('conditioned', 'independent'):
        s = col(valid, method + '_score')
        cutoff = np.sort(s)[-k]
        w = (s > cutoff).astype(float)
        w[s == cutoff] = (k - w.sum()) / (s == cutoff).sum()
        results[method] = dict(n=k, cutoff=cutoff, accepted_em=(w * col(valid, 'em')).sum()/k,
                               zerr=(w * col(valid, method + '_zerr')).sum()/k)
    return results


def calibration(data):
    target = (col(data, 'em') == 1) & (col(data, 'independent_recall') > 0)
    counts = np.array([r['branch'] == 'counting' for r in data])
    feasible = col(data, 'feasible') == 1
    scores = col(data, 'independent_score')
    options = []
    for t in range(20, 96, 5):
        predicted = feasible & np.where(counts, accepted(data), scores >= t/100)
        options.append(dict(tau=t/100, proxy_f1=2*(target & predicted).sum() /
                            (target.sum() + predicted.sum())))
    return max(options, key=lambda r: r['proxy_f1'])



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-root', type=Path, default=Path('data'))
    cli.add_argument('--output', type=Path, default=Path('results/decisions.json'))
    args = cli.parse_args()
    test = load(args.data_root, 'test')
    val = load(args.data_root, 'validation')
    rewrites = load(args.data_root, 'rewrites')
    strata = group(test, 'stratum')
    spatial, counts = strata['spatial_relation'], strata['counting']
    result = dict(validation=calibration(val),
                  matched_proposals=int(col(test, 'matched').sum()))
    result['table4'] = {k: localization(v) for k,v in group(test, 'dataset', 'source').items()}
    result['table5'] = {k: localization(v, ci=False) for k,v in group(test, 'dataset', 'stratum').items()}
    result['table7'] = {k: localization(v, 'conditioned') for k,v in group(spatial, 'dataset').items()}
    result['table9'] = {m + '/' + rule: decisions(test, m, rule)
                        for m in ('conditioned', 'independent') for rule in ('soft', 'exact')}
    neg = 1-col(test, 'em')
    drop = accepted(test, 'conditioned', 'soft').astype(float) - accepted(test)
    result['factorial_far_reduction_ci95'] = interval(test, drop*neg, neg)
    result['matched_spatial'] = spatial_matched(spatial)
    sets = dict(group(counts, 'dataset'), pooled=counts)
    result['table10'] = {k + '/' + rule: decisions(v, 'independent', rule)
                         for k,v in sets.items() for rule in ('soft', 'exact')}
    removed = accepted(counts, rule='soft') & ~accepted(counts)
    misses = removed & (col(counts, 'em') == 0)
    result['soft_only'] = dict(proposals=int(removed.sum()), nonmatching=int(misses.sum()),
        nonmatching_perfect_f1=int((misses & (col(counts, 'independent_f1') == 1)).sum()))
    unparsable = [r for r in counts if r['parsed_count'] is None]
    incorrect = [r for r in counts if r['parsed_count'] is not None and
                 int(r['parsed_count']) != int(r['reference_count'])]
    result['numeric_counts'] = dict(unparseable=len(unparsable), wrong=len(incorrect))
    for rule in ('soft', 'exact'):
        result['numeric_counts'][rule] = dict(
            unparseable_accepted=int(accepted(unparsable, rule=rule).sum()),
            wrong_accepted=int(accepted(incorrect, rule=rule).sum()))

    parsed = {r['rewrite_id']: r['branch'] == r['stratum'] for r in rewrites}
    result['rewrite_parser'] = dict(n=len(parsed), correct=sum(parsed.values()))
    result['table12'] = {k: localization(v) for k, v in group(rewrites, 'dataset', 'source').items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Metrics saved to {args.output}')


if __name__ == '__main__':
    main()
