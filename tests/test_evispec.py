import json
import tempfile
import unittest
from pathlib import Path

from evispec import interpret, verify
from evispec.dataset import SOURCES, records
from evispec.evaluate import localization, measure, summarize
from evispec.verifier import similarity


def region(key, text, x=0, y=0, width=10):
    return {"id": key, "text": text, "bbox": [x, y, x + width, y + 10]}


class VerificationTest(unittest.TestCase):
    def test_same_target_different_answer(self):
        pool = [region("a", "MOYOCK"), region("b", "STA", y=20), region("c", "FIRE", x=50)]
        q = "What text is below 'MOYOCK'?"
        good, bad = (verify(q, answer, pool) for answer in ("STA", "FIRE"))
        self.assertEqual(good["anchor_id"], "a")
        self.assertEqual(good["selected_ids"], ["b"])
        self.assertEqual(bad["selected_ids"], ["b"])
        self.assertEqual((good["score"], bad["score"]), (1, 0.5))
        self.assertEqual(good["state"], "supported")
        self.assertEqual(bad["state"], "answer_evidence_mismatch")

    def test_literal_localization(self):
        pool = [region("a", "ABOVE"), region("b", "green", y=20)]
        result = verify("Which text box contains 'ABOVE'?", "green", pool)
        self.assertEqual(result["specification"]["requirement"], "evidence_selection")
        self.assertEqual(result["selected_ids"], ["a"])
        self.assertEqual(result["state"], "answer_evidence_mismatch")

    def test_precedence(self):
        spec = interpret("How many boxes are below 'A'?")
        self.assertEqual((spec.requirement, spec.relation), ("spatial_relation", "below"))
        self.assertEqual(interpret("Count the text containing digits.").attribute, "digits")

    def test_count_score_and_decision(self):
        q = "How many text instances contain digits?"
        pool = [region(str(i), str(i)) for i in range(10)] + [region("other", "foo")]
        good = verify(q, "ten", pool)
        near = verify(q, "8", pool)
        self.assertEqual(good["selected_ids"], [str(i) for i in range(10)])
        self.assertEqual(good["selected_ids"], near["selected_ids"])
        self.assertEqual(good["state"], "supported")
        self.assertEqual(near["score"], 0.8)
        self.assertEqual(near["state"], "answer_evidence_mismatch")
        self.assertEqual(verify(q, "many", pool)["state"], "answer_evidence_mismatch")

    def test_count_limits(self):
        pool = [region(str(i), "fruit") for i in range(25)]
        self.assertEqual(len(verify("How many words?", "20", pool)["selected_ids"]), 20)
        self.assertEqual(verify("Count three words.", "2", pool[:2])["state"],
                         "insufficient_evidence")

    def test_feasibility_precedes_agreement(self):
        pool = [region("a", "tea"), region("b", "coffee", y=20)]
        for question in ("How many words contain digits?", "What text is right of 'tea'?",
                         "What text is below '&'?"):
            with self.subTest(question=question):
                self.assertEqual(verify(question, "2", pool)["state"], "insufficient_evidence")
        for candidates in ([], [region("empty", "...")]):
            self.assertEqual(verify("Read", "", candidates)["state"], "no_readable_evidence")

    def test_attributes_and_ties(self):
        pool = [region("a", "cafe"), region("b", "cafe", width=20)]
        self.assertEqual(verify("Read", "cafe", pool)["selected_ids"], ["a"])
        self.assertEqual(verify("Largest area?", "cafe", pool)["selected_ids"], ["b"])
        pool[1]["confidence"] = 0.9
        self.assertEqual(verify("Read", "cafe", pool)["selected_ids"], ["b"])
        with self.assertRaises(ValueError):
            verify("Read", "cafe", [pool[0], pool[0]])

    def test_similarity(self):
        self.assertEqual(similarity("COFFEE!", "coffee"), 1)
        self.assertEqual(similarity("Sushi", "Sushi bar"), 5 / 9)
        self.assertEqual(similarity("red hat", "hat red"), 1)
        self.assertAlmostEqual(similarity("cake", "cafe"), 0.75)
        self.assertAlmostEqual(similarity('{\n  "cafe"\n}', "cafe"), 4 / 6)


class EvaluationTest(unittest.TestCase):
    def test_ocr_join_and_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sid = "totaltext_test_1_region_reading_0"
            node = {"instance_id": "box", "text": "tea", "bbox": [4, 5, 10, 15]}

            def write(name, row):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps([row]), encoding="utf-8")

            write("benchmarks/totaltext/benchmark.json",
                  dict(sample_id=sid, image_id=1, question="Read", answer="tea",
                       evidence=[node], task_type="region_reading"))
            write("ocr/bridging/totaltext.json", dict(sample_id=sid, evidence=[node]))
            for source in SOURCES:
                write(f"answers/{source}/totaltext.json",
                      dict(sample_id=sid.replace("_test_", "_test_noise_"), answer="tea"))
            rows = list(records(root, "totaltext", "test"))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["reference_boxes"], [[4, 5, 14, 20]])
            out = summarize([measure(row) for row in rows], paired=True)
            self.assertEqual((out["f1"], out["coverage"], out["far"]), (1, 1, None))
            self.assertEqual(out["delta_f1_ci95"], [0, 0])
            write("ocr/bridging/totaltext.json", dict(sample_id=sid + "x", evidence=[node]))
            with self.assertRaises(ValueError):
                list(records(root, "totaltext", "test"))

    def test_greedy_matching(self):
        box = [0, 0, 10, 10]
        p, r, f1 = localization([box, box], [box])
        self.assertEqual((p, r, f1), (0.5, 1, 2 / 3))
        self.assertEqual(localization([], [box]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
