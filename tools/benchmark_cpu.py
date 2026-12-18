"""Time the public CPU verifier on preloaded proposals, excluding OCR and generation."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evispec.dataset import DATASETS, records
from evispec.verifier import verify


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root", type=Path, default=Path("data"))
    cli.add_argument("--output", type=Path, default=Path("results/runtime.json"))
    args = cli.parse_args()
    core = None
    if hasattr(os, "sched_setaffinity"):
        core = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {core})
    pools, jobs = {}, []
    for ds in DATASETS:
        for r in records(args.data_root / "artifacts", ds, "test"):
            pool = pools.setdefault((ds, r["sample_id"]), r["candidates"])
            jobs.append((r["question"], r["answer"], pool))
    random.Random(20261215).shuffle(jobs)
    for arg in jobs[:200]:
        verify(*arg)
    times = []
    for arg in jobs:
        start = perf_counter_ns()
        verify(*arg)
        times.append(perf_counter_ns() - start)
    median, p95 = np.percentile(np.asarray(times) / 1e6, [50, 95])
    result = dict(n=len(times), pinned_cpu=core, median_ms=median, p95_ms=p95)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Local verification times saved to {args.output}")


if __name__ == "__main__":
    main()
