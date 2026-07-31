from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _raw_keys(record: dict[str, Any]) -> list[str]:
    return sorted(str(key) for key in record.keys())


def _metadata(record: dict[str, Any], source_path: str | Path | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = dict(record.get("metadata", {})) if isinstance(record.get("metadata"), dict) else {}
    if source_path is not None:
        metadata["source_path"] = str(source_path)
    metadata["raw_keys"] = _raw_keys(record)
    if extra:
        metadata.update(extra)
    return metadata


def _points_from_any(value: Any) -> list[list[float]]:
    if not value:
        return []
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, (int, float, str)) for item in value):
        numbers = [_as_float(item) for item in value]
        clean = [item for item in numbers if item is not None]
        return [[clean[index], clean[index + 1]] for index in range(0, len(clean) - 1, 2)]
    points: list[list[float]] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                x = _as_float(item[0])
                y = _as_float(item[1])
                if x is not None and y is not None:
                    points.append([x, y])
    return points


def bbox_to_polygon(bbox: list[Any] | tuple[Any, ...] | None) -> list[list[float]]:
    values = [_as_float(item) for item in (bbox or [])[:4]]
    if len(values) < 4 or any(item is None for item in values):
        return []
    x, y, width, height = [float(item) for item in values]
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


def polygon_to_bbox(polygon: list[Any] | tuple[Any, ...] | None) -> list[float]:
    points = _points_from_any(polygon)
    if not points:
        return [0.0, 0.0, 0.0, 0.0]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min = min(xs)
    y_min = min(ys)
    return [x_min, y_min, max(xs) - x_min, max(ys) - y_min]


def _bbox_from_record(record: dict[str, Any]) -> list[float]:
    bbox = record.get("bbox") or record.get("box")
    if bbox:
        values = [_as_float(item) for item in list(bbox)[:4]]
        if len(values) >= 4 and all(item is not None for item in values):
            return [float(item) for item in values]
    polygon = record.get("polygon") or record.get("points") or record.get("det_polygon") or record.get("poly")
    return polygon_to_bbox(polygon)


def _polygon_from_record(record: dict[str, Any], bbox: list[float]) -> list[list[float]]:
    polygon = record.get("polygon") or record.get("points") or record.get("det_polygon") or record.get("poly")
    points = _points_from_any(polygon)
    return points or bbox_to_polygon(bbox)


def _confidence_from_record(record: dict[str, Any], preferred_keys: list[str] | None = None) -> float | None:
    keys = preferred_keys or ["confidence", "score", "rec_score", "det_score"]
    for key in keys:
        value = _as_float(record.get(key))
        if value is not None:
            return value
    return None


def normalize_text_node(
    record: dict[str, Any],
    *,
    source_path: str | Path | None = None,
    fallback_id: str,
    source: str,
    extra_metadata: dict[str, Any] | None = None,
) -> TextNode:
    bbox = _bbox_from_record(record)
    polygon = _polygon_from_record(record, bbox)
    node_id = record.get("node_id") or record.get("instance_id") or record.get("line_id") or record.get("id") or fallback_id
    return TextNode(
        node_id=str(node_id),
        text=str(record.get("text") or record.get("rec_text") or record.get("transcription") or record.get("label") or ""),
        bbox=bbox,
        polygon=polygon,
        confidence=_confidence_from_record(record),
        source=source,
        metadata=_metadata(record, source_path, extra_metadata),
    )


def normalize_benchmark_record(record: dict[str, Any], *, source_path: str | Path | None = None) -> TextEvidenceSample:
    sample_id = str(record.get("sample_id", ""))
    evidence_records = record.get("evidence") or record.get("evidence_nodes") or []
    evidence_nodes = [
        normalize_text_node(
            item,
            source_path=source_path,
            fallback_id=f"{sample_id}:evidence:{index}",
            source="benchmark_evidence",
            extra_metadata={"sample_id": sample_id},
        )
        for index, item in enumerate(evidence_records)
        if isinstance(item, dict)
    ]
    return TextEvidenceSample(
        sample_id=sample_id,
        dataset=str(record.get("dataset", "")),
        split=str(record.get("split", "")),
        image_id=str(record.get("image_id", "")),
        image_path=str(record.get("image_path", "")),
        task_type=str(record.get("task_type", "")),
        question=str(record.get("question", "")),
        answer=str(record.get("answer", "")),
        evidence_nodes=evidence_nodes,
        difficulty_tags=[str(item) for item in record.get("difficulty_tags", [])],
        metadata=_metadata(record, source_path),
    )


def normalize_prediction_record(record: dict[str, Any], *, source_path: str | Path | None = None) -> EvidenceCandidate:
    sample_id = str(record.get("sample_id", ""))
    evidence_payload = record.get("evidence") or record.get("evidence_nodes") or []
    evidence_nodes: list[TextNode] = []
    evidence_node_ids: list[str] = []
    for index, item in enumerate(evidence_payload):
        if isinstance(item, dict):
            node = normalize_text_node(
                item,
                source_path=source_path,
                fallback_id=f"{sample_id}:prediction:{index}",
                source="prediction_evidence",
                extra_metadata={"sample_id": sample_id},
            )
            evidence_nodes.append(node)
            evidence_node_ids.append(node.node_id)
        else:
            evidence_node_ids.append(str(item))
    metadata = _metadata(record, source_path, {"evidence_nodes": [node.to_dict() for node in evidence_nodes]})
    return EvidenceCandidate(
        candidate_id=str(record.get("candidate_id") or f"{sample_id}::prediction"),
        sample_id=sample_id,
        answer=str(record.get("answer", "")),
        evidence_node_ids=evidence_node_ids,
        hyperedge_ids=[str(item) for item in record.get("hyperedge_ids", [])],
        score=float(record.get("score", 0.0) or 0.0),
        metadata=metadata,
    )


def _list_get(items: Any, index: int) -> Any:
    if isinstance(items, (list, tuple)) and index < len(items):
        return items[index]
    return None


def _normalize_mmocr_prediction(record: dict[str, Any], source_path: str | Path | None) -> list[TextNode]:
    prediction = record.get("prediction") if isinstance(record.get("prediction"), dict) else {}
    texts = prediction.get("rec_texts") or []
    polygons = prediction.get("det_polygons") or []
    rec_scores = prediction.get("rec_scores") or []
    det_scores = prediction.get("det_scores") or []
    count = max(len(texts), len(polygons), len(rec_scores), len(det_scores))
    nodes: list[TextNode] = []
    for index in range(count):
        item = {
            "text": _list_get(texts, index) or "",
            "polygon": _list_get(polygons, index) or [],
            "rec_score": _list_get(rec_scores, index),
            "det_score": _list_get(det_scores, index),
        }
        extra = {
            "doc_id": str(record.get("doc_id", "")),
            "condition": str(record.get("condition", "")),
            "view_index": record.get("view_index"),
            "raw_record_keys": _raw_keys(record),
            "det_score": _list_get(det_scores, index),
            "rec_score": _list_get(rec_scores, index),
        }
        node = normalize_text_node(
            item,
            source_path=source_path,
            fallback_id=f"{record.get('doc_id', '')}:{record.get('condition', '')}:v{record.get('view_index', 0)}:{index}",
            source="raw_ocr",
            extra_metadata=extra,
        )
        nodes.append(node)
    return nodes


def _normalize_text_spotter_prediction(record: dict[str, Any], source_path: str | Path | None) -> list[TextNode]:
    prediction = record.get("prediction") if isinstance(record.get("prediction"), dict) else {}
    instances = prediction.get("instances") or []
    nodes: list[TextNode] = []
    for index, instance in enumerate(instances):
        if not isinstance(instance, dict):
            continue
        extra = {
            "doc_id": str(record.get("doc_id", "")),
            "condition": str(record.get("condition", "")),
            "view_index": record.get("view_index"),
            "model_family": prediction.get("model_family", ""),
            "geometry_field": prediction.get("geometry_field", ""),
            "raw_record_keys": _raw_keys(record),
        }
        node = normalize_text_node(
            instance,
            source_path=source_path,
            fallback_id=f"{record.get('doc_id', '')}:{record.get('condition', '')}:v{record.get('view_index', 0)}:{index}",
            source="raw_ocr",
            extra_metadata=extra,
        )
        nodes.append(node)
    return nodes


def normalize_raw_ocr_record(record: dict[str, Any], *, source_path: str | Path | None = None) -> list[TextNode]:
    prediction = record.get("prediction") if isinstance(record.get("prediction"), dict) else {}
    if "rec_texts" in prediction or "det_polygons" in prediction:
        return _normalize_mmocr_prediction(record, source_path)
    if "instances" in prediction:
        return _normalize_text_spotter_prediction(record, source_path)
    return []
