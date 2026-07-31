from __future__ import annotations

import unittest

from hyperteg.data.schema import TextEvidenceSample
from hyperteg.experiments.specification_conditioned_v1.asset_adapters import (
    TEST_TO_TEST_NOISE,
    adapt_candidate_index,
    adapt_sample_id,
    adapt_samples,
)


def _sample(sample_id: str) -> TextEvidenceSample:
    return TextEvidenceSample(
        sample_id=sample_id,
        dataset="totaltext",
        split="test",
        image_id="0",
        image_path="",
        task_type="region_reading",
        question="What does the sign say?",
        answer="Example",
        evidence_nodes=[],
    )


class AssetAdapterTest(unittest.TestCase):
    def test_maps_only_the_documented_test_prefix(self) -> None:
        sample_id = "totaltext_test_0_region_reading_0"
        expected = "totaltext_test_noise_0_region_reading_0"
        self.assertEqual(adapt_sample_id("totaltext", sample_id, TEST_TO_TEST_NOISE), expected)
        self.assertEqual(adapt_samples([_sample(sample_id)], TEST_TO_TEST_NOISE)[0].sample_id, expected)
        self.assertEqual(
            set(adapt_candidate_index({sample_id: []}, "totaltext", TEST_TO_TEST_NOISE)),
            {expected},
        )

    def test_rejects_already_adapted_or_unexpected_ids(self) -> None:
        with self.assertRaises(ValueError):
            adapt_sample_id("totaltext", "totaltext_test_noise_0_region_reading_0", TEST_TO_TEST_NOISE)
        with self.assertRaises(ValueError):
            adapt_sample_id("totaltext", "totaltext_train_0_region_reading_0", TEST_TO_TEST_NOISE)


if __name__ == "__main__":
    unittest.main()
