from __future__ import annotations

import json
import unittest
from pathlib import Path

from hyperteg.experiments.specification_conditioned_v1.specification import derive_specification


class SpecificationSmokeTest(unittest.TestCase):
    def test_fixture_queries_activate_expected_constraints(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "specifications.json"
        for expected in json.loads(fixture.read_text(encoding="utf-8")):
            specification = derive_specification(expected["question"], k_max=20)
            for field in (
                "relation_required",
                "relation",
                "anchor",
                "set_required",
                "minimum_cardinality",
                "maximum_cardinality",
            ):
                self.assertEqual(getattr(specification, field), expected[field], field)


if __name__ == "__main__":
    unittest.main()
