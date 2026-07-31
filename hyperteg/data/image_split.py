from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from hyperteg.data.schema import TextEvidenceSample


@dataclass(frozen=True)
class ImageDisjointSplit:
    validation_image_ids: list[str]
    test_image_ids: list[str]
    validation_sample_ids: list[str]
    test_sample_ids: list[str]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "validation_image_ids": self.validation_image_ids,
            "test_image_ids": self.test_image_ids,
            "validation_sample_ids": self.validation_sample_ids,
            "test_sample_ids": self.test_sample_ids,
        }


def image_group_key(sample: TextEvidenceSample) -> str:
    if sample.image_id:
        return str(sample.image_id)
    if sample.image_path:
        return str(sample.image_path)
    return str(sample.sample_id)


def make_image_disjoint_split(
    samples: list[TextEvidenceSample],
    *,
    validation_fraction: float = 0.2,
    seed: int = 20260721,
) -> ImageDisjointSplit:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    grouped: dict[str, list[TextEvidenceSample]] = defaultdict(list)
    for sample in samples:
        grouped[image_group_key(sample)].append(sample)
    image_ids = sorted(grouped)
    if len(image_ids) < 2:
        raise ValueError("at least two distinct images are required")

    rng = random.Random(seed)
    rng.shuffle(image_ids)
    validation_count = max(1, min(len(image_ids) - 1, round(len(image_ids) * validation_fraction)))
    validation_images = set(image_ids[:validation_count])
    test_images = set(image_ids[validation_count:])

    validation_samples = sorted(
        sample.sample_id for sample in samples if image_group_key(sample) in validation_images
    )
    test_samples = sorted(sample.sample_id for sample in samples if image_group_key(sample) in test_images)
    return ImageDisjointSplit(
        validation_image_ids=sorted(validation_images),
        test_image_ids=sorted(test_images),
        validation_sample_ids=validation_samples,
        test_sample_ids=test_samples,
    )


def split_audit(samples: list[TextEvidenceSample], split: ImageDisjointSplit) -> dict[str, object]:
    validation_images = set(split.validation_image_ids)
    test_images = set(split.test_image_ids)
    validation_samples = set(split.validation_sample_ids)
    test_samples = set(split.test_sample_ids)
    return {
        "source_sample_count": len(samples),
        "source_image_count": len({image_group_key(sample) for sample in samples}),
        "validation_sample_count": len(validation_samples),
        "test_sample_count": len(test_samples),
        "validation_image_count": len(validation_images),
        "test_image_count": len(test_images),
        "image_overlap_count": len(validation_images & test_images),
        "sample_overlap_count": len(validation_samples & test_samples),
        "validation_task_counts": dict(
            sorted(Counter(sample.task_type for sample in samples if sample.sample_id in validation_samples).items())
        ),
        "test_task_counts": dict(
            sorted(Counter(sample.task_type for sample in samples if sample.sample_id in test_samples).items())
        ),
    }
