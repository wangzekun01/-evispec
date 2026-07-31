from __future__ import annotations

import random
from typing import Iterable


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(max(int(round((len(ordered) - 1) * q)), 0), len(ordered) - 1)
    return ordered[index]


def bootstrap_ci(
    values: list[float],
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 13,
) -> dict[str, float | int]:
    if not values:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0, "iterations": iterations, "confidence": confidence}
    rng = random.Random(seed)
    estimates: list[float] = []
    n = len(values)
    for _ in range(iterations):
        estimates.append(_mean(values[rng.randrange(n)] for _ in range(n)))
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": _mean(values),
        "lower": _quantile(estimates, alpha),
        "upper": _quantile(estimates, 1.0 - alpha),
        "iterations": iterations,
        "confidence": confidence,
    }


def paired_bootstrap_delta_ci(
    baseline_values: list[float],
    comparison_values: list[float],
    *,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 13,
) -> dict[str, float | int]:
    n = min(len(baseline_values), len(comparison_values))
    if n == 0:
        return {
            "baseline_mean": 0.0,
            "comparison_mean": 0.0,
            "mean_delta": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "iterations": iterations,
            "confidence": confidence,
        }
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        indices = [rng.randrange(n) for _ in range(n)]
        base = _mean(baseline_values[index] for index in indices)
        comp = _mean(comparison_values[index] for index in indices)
        deltas.append(comp - base)
    alpha = (1.0 - confidence) / 2.0
    baseline = baseline_values[:n]
    comparison = comparison_values[:n]
    return {
        "baseline_mean": _mean(baseline),
        "comparison_mean": _mean(comparison),
        "mean_delta": _mean(comparison) - _mean(baseline),
        "lower": _quantile(deltas, alpha),
        "upper": _quantile(deltas, 1.0 - alpha),
        "iterations": iterations,
        "confidence": confidence,
    }
