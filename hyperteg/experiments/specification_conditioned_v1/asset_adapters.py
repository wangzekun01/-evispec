"""Deterministic compatibility adapters for versioned EviSpec assets.

Adapters operate only on sample identifiers in memory. They never reorder rows,
rewrite questions or answers, or alter OCR node contents.
"""

from __future__ import annotations

from dataclasses import replace
from hyperteg.data.schema import TextEvidenceSample, TextNode


NO_ADAPTER = "none"
TEST_TO_TEST_NOISE = "test_to_test_noise"
ADAPTER_CHOICES = (NO_ADAPTER, TEST_TO_TEST_NOISE)

def adapt_sample_id(dataset: str, sample_id: str, adapter: str) -> str:
    """Return the canonical identifier for an explicitly selected adapter.

    ``test_to_test_noise`` maps exactly
    ``{dataset}_test_{suffix}`` to ``{dataset}_test_noise_{suffix}``. It is
    deliberately strict so that a new asset version cannot be matched by row
    order or by an inferred identifier rule.
    """

    if adapter == NO_ADAPTER:
        return sample_id
    if adapter != TEST_TO_TEST_NOISE:
        raise ValueError(f"Unknown sample-ID adapter: {adapter}")

    source_prefix = f"{dataset}_test_"
    target_prefix = f"{dataset}_test_noise_"
    if sample_id.startswith(target_prefix):
        raise ValueError(
            f"Adapter {adapter} expects an unadapted {dataset} test ID, got: {sample_id}"
        )
    if not sample_id.startswith(source_prefix):
        raise ValueError(
            f"Adapter {adapter} cannot map this {dataset} sample ID: {sample_id}"
        )
    suffix = sample_id[len(source_prefix) :]
    if not suffix:
        raise ValueError(f"Adapter {adapter} found an empty sample-ID suffix: {sample_id}")
    return target_prefix + suffix


def adapt_samples(
    samples: list[TextEvidenceSample],
    adapter: str,
) -> list[TextEvidenceSample]:
    """Apply a sample-ID adapter without changing sample content or order."""

    if adapter == NO_ADAPTER:
        return samples
    adapted = [
        replace(sample, sample_id=adapt_sample_id(sample.dataset, sample.sample_id, adapter))
        for sample in samples
    ]
    if len({sample.sample_id for sample in adapted}) != len(adapted):
        raise ValueError(f"Sample-ID collision after applying adapter {adapter}")
    return adapted


def adapt_candidate_index(
    candidates: dict[str, list[TextNode]],
    dataset: str,
    adapter: str,
) -> dict[str, list[TextNode]]:
    """Apply a sample-ID adapter to candidate-index keys only."""

    if adapter == NO_ADAPTER:
        return candidates
    adapted = {
        adapt_sample_id(dataset, sample_id, adapter): nodes
        for sample_id, nodes in candidates.items()
    }
    if len(adapted) != len(candidates):
        raise ValueError(f"Candidate-ID collision after applying adapter {adapter}")
    return adapted
