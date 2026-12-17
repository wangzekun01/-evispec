"""Join frozen EviSpec questions, OCR pools and fixed answers by sample ID."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator, Optional

DATASETS = ("totaltext", "ctw1500")
SOURCES = (
    "InternVL3-9B",
    "Qwen2.5-VL-7B",
    "Qwen2.5-VL-72B",
    "Molmo-7B-O-0924",
    "MiniCPM-V-4.6",
)


def _index(path: Path, adapt_for: Optional[str] = None) -> dict[str, dict]:
    """Only benchmark and OCR IDs need the test-to-test_noise mapping."""
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)

    index = {}
    for row in rows:
        sid = row["sample_id"]
        if adapt_for:
            prefix = f"{adapt_for}_test_"
            if not sid.startswith(prefix) or sid.startswith(prefix + "noise_"):
                raise ValueError(f"Unexpected unadapted sample ID: {sid}")
            sid = prefix + "noise_" + sid[len(prefix):]
        if sid in index:
            raise ValueError(f"Duplicate sample ID in {path.name}: {sid}")
        index[sid] = row
    return index


def _aligned(path, samples, field, adapt_for=None):
    index = _index(path, adapt_for)
    if index.keys() != samples.keys():
        raise ValueError(f"Sample IDs differ from the benchmark in {path.parent.name}/{path.name}")
    return {sid: row[field] for sid, row in index.items()}


def _questions(root, dataset, split, samples):
    # The published split shuffles lexicographically sorted image IDs.
    images = sorted({str(row["image_id"]) for row in samples.values()})
    random.Random(20260721).shuffle(images)
    validation = set(images[:round(0.2 * len(images))])
    if split != "rewrites":
        for sid, row in samples.items():
            if (str(row["image_id"]) in validation) == (split == "validation"):
                yield sid, {"question": row["question"]}
        return

    # Each held-out question has two rewrites and three parser evaluations.
    seen = set()
    path = root / "controlled_rewrites" / "parser_rows.jsonl"
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["dataset"] != dataset or row["split"] != "test"
                    or row["parser_variant"] != "final_parser"):
                continue
            sid, rid = row["sample_id"], row["ood_id"]
            sample = samples[sid]
            image = str(sample["image_id"])
            if rid in seen or not row["natural_paraphrase"].strip():
                raise ValueError(f"Duplicate or empty rewrite: {rid}")
            if (image in validation or image != str(row["image_id"])
                    or sample["question"] != row["original_question"]):
                raise ValueError(f"Rewrite does not match the test question: {rid}")
            seen.add(rid)
            yield sid, {
                "rewrite_id": rid,
                "original_question": sample["question"],
                "question": row["natural_paraphrase"],
            }
    if not seen:
        raise ValueError(f"No held-out rewrites for {dataset}")


def _xyxy(box) -> list[float]:
    x, y, width, height = map(float, box)
    return [x, y, x + width, y + height]


def _candidate(node: dict) -> dict:
    item = {
        "id": str(node["instance_id"]),
        "text": str(node["text"]),
        "bbox": _xyxy(node["bbox"]),
    }
    if node.get("confidence") is not None:
        item["confidence"] = float(node["confidence"])
    return item


def records(root: Path, dataset: str, split: str) -> Iterator[dict]:
    """Yield one record per question and answer source under the artifacts directory.

    Validation uses the first two sources. Test and held-out rewrites use all
    five. Boxes are in xyxy pixel coordinates. Reference fields and stratum
    are for evaluation only.
    """
    if dataset not in DATASETS or split not in ("validation", "test", "rewrites"):
        raise ValueError(f"Unknown dataset or split: {dataset}/{split}")
    root = Path(root)
    samples = _index(root / "benchmarks" / dataset / "benchmark.json", dataset)
    ocr = _aligned(root / "ocr" / "bridging" / f"{dataset}.json", samples, "evidence", dataset)
    sources = SOURCES[:2] if split == "validation" else SOURCES
    answers = {
        source: _aligned(root / "answers" / source / f"{dataset}.json", samples, "answer")
        for source in sources
    }
    for sid, question in _questions(root, dataset, split, samples):
        sample = samples[sid]
        for source in sources:
            yield {
                "dataset": dataset,
                "sample_id": sid,
                "image_id": str(sample["image_id"]),
                "source": source,
                **question,
                "answer": str(answers[source][sid]),
                "candidates": [_candidate(node) for node in ocr[sid]],
                "reference_answer": str(sample["answer"]),
                "reference_boxes": [_xyxy(node["bbox"]) for node in sample["evidence"]],
                "stratum": sample["task_type"],
            }
