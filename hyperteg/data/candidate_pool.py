from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hyperteg.data.loaders import load_evidence_predictions
from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode
from hyperteg.evaluation.metrics import evidence_scores
from hyperteg.hypergraph.utils import bbox_iou, normalize_text


@dataclass(frozen=True)
class CandidatePoolRecord:
    sample_id: str
    image_id: str
    source_type: str
    source_path: str = ""
    match_key: str = ""
    nodes: list[TextNode] = field(default_factory=list)
    coverage: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["nodes"] = [node.to_dict() for node in self.nodes]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidatePoolRecord":
        return cls(
            sample_id=str(payload.get("sample_id", "")),
            image_id=str(payload.get("image_id", "")),
            source_type=str(payload.get("source_type", "")),
            source_path=str(payload.get("source_path", "")),
            match_key=str(payload.get("match_key", "")),
            nodes=[TextNode.from_dict(item) for item in payload.get("nodes", []) if isinstance(item, dict)],
            coverage=dict(payload.get("coverage", {})),
            metadata=dict(payload.get("metadata", {})),
        )


def _strip_leading_zeros(value: str) -> str:
    stripped = value.lstrip("0")
    return stripped or "0"


def match_key_set(sample: TextEvidenceSample) -> set[str]:
    keys = {sample.sample_id}
    if sample.image_id:
        keys.add(str(sample.image_id))
        keys.add(_strip_leading_zeros(str(sample.image_id)))
    if sample.image_path:
        stem = Path(sample.image_path).stem
        keys.add(stem)
        keys.add(_strip_leading_zeros(stem))
    for key in ["doc_id", "image_id", "filename", "file_name"]:
        value = sample.metadata.get(key)
        if value:
            stem = Path(str(value)).stem
            keys.add(str(value))
            keys.add(stem)
            keys.add(_strip_leading_zeros(stem))
    return {key for key in keys if key}


def _nodes_from_prediction(prediction: EvidenceCandidate, sample_id: str, source_type: str) -> list[TextNode]:
    nodes: list[TextNode] = []
    for index, item in enumerate(prediction.metadata.get("evidence_nodes", [])):
        if not isinstance(item, dict):
            continue
        node = TextNode.from_dict(item)
        nodes.append(
            TextNode(
                node_id=f"{sample_id}::{source_type}::{node.node_id or index}",
                text=node.text,
                bbox=node.bbox,
                polygon=node.polygon,
                confidence=node.confidence,
                source="candidate_pool",
                metadata={**node.metadata, "original_node_id": node.node_id, "candidate_source_type": source_type},
            )
        )
    return nodes


def _candidate_index_from_predictions(path: Path, source_type: str) -> dict[str, list[TextNode]]:
    index: dict[str, list[TextNode]] = {}
    for prediction in load_evidence_predictions(path):
        nodes = _nodes_from_prediction(prediction, prediction.sample_id, source_type)
        index.setdefault(prediction.sample_id, []).extend(nodes)
    return index


def _candidate_index_from_nodes(nodes: list[TextNode], source_key: str | None = None) -> dict[str, list[TextNode]]:
    index: dict[str, list[TextNode]] = {}
    if source_key:
        index[source_key] = nodes
    for node in nodes:
        for key in ["sample_id", "doc_id", "image_id"]:
            value = node.metadata.get(key)
            if value:
                index.setdefault(str(value), []).append(node)
                index.setdefault(_strip_leading_zeros(str(value)), []).append(node)
    return index


def _coverage(nodes: list[TextNode], sample: TextEvidenceSample) -> dict[str, float]:
    scores = evidence_scores(nodes, sample.evidence_nodes)
    covered = 1.0 if scores["evidence_recall"] > 0 else 0.0
    text_recall = 0.0
    if sample.evidence_nodes:
        matched = 0
        for gt in sample.evidence_nodes:
            gt_text = normalize_text(gt.text)
            if gt_text and any(gt_text == normalize_text(node.text) or gt_text in normalize_text(node.text) for node in nodes):
                matched += 1
        text_recall = matched / len(sample.evidence_nodes)
    oracle_iou = 0.0
    if sample.evidence_nodes and nodes:
        oracle_iou = sum(max(bbox_iou(node, gt) for node in nodes) for gt in sample.evidence_nodes) / len(sample.evidence_nodes)
    return {
        "gt_evidence_covered": covered,
        "evidence_recall_iou_0_5": scores["evidence_recall"],
        "evidence_text_recall": text_recall,
        "oracle_mean_best_iou": oracle_iou,
    }


def build_candidate_pool(
    samples: list[TextEvidenceSample],
    candidate_source: str | Path | list[TextNode],
    *,
    source_type: str,
    source_key: str | None = None,
) -> list[CandidatePoolRecord]:
    if isinstance(candidate_source, (str, Path)):
        source_path = str(Path(candidate_source).resolve())
        index = _candidate_index_from_predictions(Path(candidate_source), source_type)
    else:
        source_path = ""
        index = _candidate_index_from_nodes(candidate_source, source_key=source_key)
    records: list[CandidatePoolRecord] = []
    for sample in samples:
        keys = match_key_set(sample)
        nodes: list[TextNode] = []
        match_key = ""
        for key in keys:
            if key in index:
                nodes = index[key]
                match_key = key
                break
        records.append(
            CandidatePoolRecord(
                sample_id=sample.sample_id,
                image_id=sample.image_id,
                source_type=source_type,
                source_path=source_path,
                match_key=match_key,
                nodes=nodes,
                coverage=_coverage(nodes, sample),
                metadata={"candidate_match_keys": sorted(keys)},
            )
        )
    return records


def write_candidate_pool_jsonl(records: list[CandidatePoolRecord], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_candidate_pool_jsonl(path: str | Path) -> list[CandidatePoolRecord]:
    records: list[CandidatePoolRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(CandidatePoolRecord.from_dict(json.loads(line)))
    return records


def candidate_pool_summary(records: list[CandidatePoolRecord]) -> dict[str, Any]:
    counts = [len(record.nodes) for record in records]
    source_counts: dict[str, int] = {}
    for record in records:
        source_counts[record.source_type] = source_counts.get(record.source_type, 0) + 1
    return {
        "sample_count": len(records),
        "samples_with_candidate_nodes": sum(1 for count in counts if count > 0),
        "avg_nodes_per_sample": sum(counts) / len(counts) if counts else 0.0,
        "median_nodes_per_sample": statistics.median(counts) if counts else 0.0,
        "max_nodes_per_sample": max(counts) if counts else 0,
        "zero_candidate_samples": [record.sample_id for record in records if not record.nodes],
        "zero_candidate_count": sum(1 for count in counts if count == 0),
        "gt_coverage_iou_0_5": sum(record.coverage.get("gt_evidence_covered", 0.0) for record in records) / len(records) if records else 0.0,
        "mean_evidence_recall_iou_0_5": sum(record.coverage.get("evidence_recall_iou_0_5", 0.0) for record in records) / len(records) if records else 0.0,
        "mean_text_recall": sum(record.coverage.get("evidence_text_recall", 0.0) for record in records) / len(records) if records else 0.0,
        "mean_oracle_best_iou": sum(record.coverage.get("oracle_mean_best_iou", 0.0) for record in records) / len(records) if records else 0.0,
        "candidate_source_distribution": source_counts,
    }
