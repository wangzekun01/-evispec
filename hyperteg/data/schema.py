from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, List


Point = List[float]
BBox = List[float]


def _float_list(values: list[Any], default: list[float] | None = None) -> list[float]:
    source = values if values else (default or [])
    return [float(value) for value in source]


def _polygon(values: list[Any]) -> list[Point]:
    polygon: list[Point] = []
    for item in values:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            polygon.append([float(item[0]), float(item[1])])
    return polygon


@dataclass(frozen=True)
class TextNode:
    node_id: str
    text: str
    bbox: BBox
    polygon: list[Point] = field(default_factory=list)
    confidence: float | None = None
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextNode":
        confidence = data.get("confidence")
        return cls(
            node_id=str(data.get("node_id") or data.get("instance_id") or data.get("line_id")),
            text=str(data.get("text", "")),
            bbox=_float_list(list(data.get("bbox", [])), default=[0.0, 0.0, 0.0, 0.0]),
            polygon=_polygon(list(data.get("polygon", []))),
            confidence=float(confidence) if confidence is not None else None,
            source=str(data.get("source", "")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class Hyperedge:
    edge_id: str
    node_ids: list[str]
    edge_type: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Hyperedge":
        return cls(
            edge_id=str(data["edge_id"]),
            node_ids=[str(item) for item in data.get("node_ids", [])],
            edge_type=str(data.get("edge_type", "")),
            weight=float(data.get("weight", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class EvidenceCandidate:
    candidate_id: str
    sample_id: str
    answer: str
    evidence_node_ids: list[str]
    hyperedge_ids: list[str] = field(default_factory=list)
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceCandidate":
        return cls(
            candidate_id=str(data["candidate_id"]),
            sample_id=str(data["sample_id"]),
            answer=str(data.get("answer", "")),
            evidence_node_ids=[str(item) for item in data.get("evidence_node_ids", [])],
            hyperedge_ids=[str(item) for item in data.get("hyperedge_ids", [])],
            score=float(data.get("score", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class TextEvidenceSample:
    sample_id: str
    dataset: str
    split: str
    image_id: str
    image_path: str
    task_type: str
    question: str
    answer: str
    evidence_nodes: list[TextNode]
    difficulty_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def evidence_node_ids(self) -> list[str]:
        return [node.node_id for node in self.evidence_nodes]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextEvidenceSample":
        evidence_payload = data.get("evidence_nodes", data.get("evidence", []))
        return cls(
            sample_id=str(data["sample_id"]),
            dataset=str(data.get("dataset", "")),
            split=str(data.get("split", "")),
            image_id=str(data.get("image_id", "")),
            image_path=str(data.get("image_path", "")),
            task_type=str(data.get("task_type", "")),
            question=str(data.get("question", "")),
            answer=str(data.get("answer", "")),
            evidence_nodes=[TextNode.from_dict(item) for item in evidence_payload],
            difficulty_tags=[str(item) for item in data.get("difficulty_tags", [])],
            metadata=dict(data.get("metadata", {})),
        )
