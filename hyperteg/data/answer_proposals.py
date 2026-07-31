from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hyperteg.data.loaders import load_evidence_predictions
from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode


@dataclass(frozen=True)
class AnswerProposal:
    sample_id: str
    proposal_id: str
    answer_text: str
    source_type: str
    source_path: str = ""
    confidence: float | None = None
    original_evidence: list[TextNode] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["original_evidence"] = [node.to_dict() for node in self.original_evidence]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnswerProposal":
        confidence = payload.get("confidence")
        return cls(
            sample_id=str(payload.get("sample_id", "")),
            proposal_id=str(payload.get("proposal_id") or f"{payload.get('sample_id', '')}::proposal"),
            answer_text=str(payload.get("answer_text", "")),
            source_type=str(payload.get("source_type", "")),
            source_path=str(payload.get("source_path", "")),
            confidence=float(confidence) if confidence is not None else None,
            original_evidence=[TextNode.from_dict(item) for item in payload.get("original_evidence", []) if isinstance(item, dict)],
            metadata=dict(payload.get("metadata", {})),
        )


def _prediction_evidence(prediction: EvidenceCandidate) -> list[TextNode]:
    evidence: list[TextNode] = []
    for item in prediction.metadata.get("evidence_nodes", []):
        if isinstance(item, TextNode):
            evidence.append(item)
        elif isinstance(item, dict):
            evidence.append(TextNode.from_dict(item))
    return evidence


def proposal_from_prediction(prediction: EvidenceCandidate, *, source_type: str, source_path: str = "") -> AnswerProposal:
    return AnswerProposal(
        sample_id=prediction.sample_id,
        proposal_id=f"{prediction.sample_id}::{source_type}",
        answer_text=prediction.answer,
        source_type=source_type,
        source_path=source_path or str(prediction.metadata.get("source_path", "")),
        confidence=prediction.score if prediction.score else None,
        original_evidence=_prediction_evidence(prediction),
        metadata={
            "candidate_id": prediction.candidate_id,
            "evidence_node_ids": prediction.evidence_node_ids,
            "hyperedge_ids": prediction.hyperedge_ids,
        },
    )


def proposal_from_ground_truth(sample: TextEvidenceSample) -> AnswerProposal:
    return AnswerProposal(
        sample_id=sample.sample_id,
        proposal_id=f"{sample.sample_id}::gt",
        answer_text=sample.answer,
        source_type="gt",
        original_evidence=sample.evidence_nodes,
        metadata={"oracle": True},
    )


def empty_answer_proposal(sample: TextEvidenceSample, *, source_type: str = "empty") -> AnswerProposal:
    return AnswerProposal(
        sample_id=sample.sample_id,
        proposal_id=f"{sample.sample_id}::{source_type}",
        answer_text="",
        source_type=source_type,
        metadata={"diagnostic_control": True},
    )


def proposal_from_ocr_candidate(sample: TextEvidenceSample, nodes: list[TextNode]) -> AnswerProposal:
    best = max(nodes, key=lambda node: float(node.confidence) if node.confidence is not None else 0.0, default=None)
    return AnswerProposal(
        sample_id=sample.sample_id,
        proposal_id=f"{sample.sample_id}::ocr_candidate",
        answer_text=best.text if best else "",
        source_type="ocr_candidate",
        confidence=best.confidence if best else None,
        original_evidence=[best] if best else [],
        metadata={"heuristic": "highest_confidence_ocr_text"},
    )


def load_answer_proposals_from_predictions(
    path: str | Path,
    *,
    source_type: str,
    limit: int | None = None,
) -> list[AnswerProposal]:
    source_path = str(Path(path).resolve())
    return [
        proposal_from_prediction(prediction, source_type=source_type, source_path=source_path)
        for prediction in load_evidence_predictions(path, limit=limit)
    ]


def _load_records(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
                    if limit is not None and len(records) >= limit:
                        break
        return records
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload[:limit] if isinstance(item, dict)]
    if isinstance(payload, dict):
        values = list(payload.values()) if all(isinstance(value, dict) for value in payload.values()) else [payload]
        return [item for item in values[:limit] if isinstance(item, dict)]
    return []


def _json_from_response(response: str) -> dict[str, Any]:
    text = str(response).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r'"answer"\s*:\s*"([^"]*)"', text, flags=re.DOTALL)
    if match:
        return {"answer": match.group(1)}
    return {"answer": text}


def load_vlm_answer_proposals(path: str | Path, *, limit: int | None = None) -> list[AnswerProposal]:
    source_path = str(Path(path).resolve())
    proposals: list[AnswerProposal] = []
    for record in _load_records(path, limit=limit):
        sample_id = str(record.get("sample_id", ""))
        if "answer" in record:
            answer = str(record.get("answer", ""))
            supporting_text = []
        else:
            parsed = _json_from_response(str(record.get("response", "")))
            answer = str(parsed.get("answer", ""))
            supporting_text = parsed.get("supporting_text") if isinstance(parsed.get("supporting_text"), list) else []
        proposals.append(
            AnswerProposal(
                sample_id=sample_id,
                proposal_id=f"{sample_id}::vlm",
                answer_text=answer,
                source_type="vlm",
                source_path=source_path,
                confidence=None,
                original_evidence=[],
                metadata={
                    "model": record.get("model", ""),
                    "mode": record.get("mode", ""),
                    "supporting_text": supporting_text,
                    "raw_keys": sorted(str(key) for key in record.keys()),
                },
            )
        )
    return proposals


def index_answer_proposals(proposals: list[AnswerProposal]) -> dict[str, AnswerProposal]:
    return {proposal.sample_id: proposal for proposal in proposals}
