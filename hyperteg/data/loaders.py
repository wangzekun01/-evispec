from __future__ import annotations

from pathlib import Path

from hyperteg.data.io import load_json_records, load_jsonl_records
from hyperteg.data.normalizers import (
    normalize_benchmark_record,
    normalize_prediction_record,
    normalize_raw_ocr_record,
)
from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode


def _records_for_path(path: str | Path, limit: int | None = None) -> list[dict]:
    candidate = Path(path)
    if candidate.suffix == ".jsonl":
        return load_jsonl_records(candidate, limit=limit)
    records = load_json_records(candidate)
    return records[:limit] if limit is not None else records


def load_text_evidence_samples(path: str | Path, limit: int | None = None) -> list[TextEvidenceSample]:
    source_path = str(Path(path).resolve())
    return [normalize_benchmark_record(record, source_path=source_path) for record in _records_for_path(path, limit=limit)]


def load_evidence_predictions(path: str | Path, limit: int | None = None) -> list[EvidenceCandidate]:
    source_path = str(Path(path).resolve())
    return [normalize_prediction_record(record, source_path=source_path) for record in _records_for_path(path, limit=limit)]


def load_raw_ocr_nodes(path: str | Path, limit: int | None = None) -> list[TextNode]:
    source_path = str(Path(path).resolve())
    nodes: list[TextNode] = []
    for record in _records_for_path(path, limit=limit):
        nodes.extend(normalize_raw_ocr_record(record, source_path=source_path))
    return nodes


def match_predictions_by_sample_id(
    samples: list[TextEvidenceSample],
    predictions: list[EvidenceCandidate],
) -> dict[str, EvidenceCandidate]:
    sample_ids = {sample.sample_id for sample in samples}
    return {prediction.sample_id: prediction for prediction in predictions if prediction.sample_id in sample_ids}
