"""Self-contained runtime helpers for specification-conditioned EviSpec.

This module intentionally contains no benchmark-task routing.  It loads the
fixed OCR pools and VLM answer proposals used by the manuscript, builds the
validation-frozen runtime configuration, and packages evidence selections for
offline evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperteg.data.answer_proposals import AnswerProposal, index_answer_proposals, load_vlm_answer_proposals
from hyperteg.data.loaders import load_evidence_predictions
from hyperteg.data.schema import EvidenceCandidate, TextNode


FIXED_VLM_SOURCES = (
    "InternVL3-9B",
    "Qwen2.5-VL-7B",
    "Qwen2.5-VL-72B",
    "Molmo-7B-O-0924",
    "MiniCPM-V-4.6",
)

CALIBRATION_SOURCES = ("InternVL3-9B", "Qwen2.5-VL-7B")


def _coerce(value: str) -> Any:
    if value in {"", "null", "None"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value.strip("'\"")


def _simple_yaml(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if not raw.startswith((" ", "\t")) and ":" in stripped:
            key, value = stripped.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                data[key] = _coerce(value)
                current = None
            else:
                data[key] = {}
                current = key
            continue
        if current and ":" in stripped:
            key, value = stripped.split(":", 1)
            data[current][key.strip()] = _coerce(value.strip())
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(text)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return _simple_yaml(text)


def asset_paths(asset_root: Path) -> dict[str, dict[str, Path]]:
    sources = ("InternVL3-9B", "Qwen2.5-VL-7B", "Qwen2.5-VL-72B", "Molmo-7B-O-0924", "MiniCPM-V-4.6")
    return {
        dataset: {
            "benchmark": asset_root / "benchmarks" / dataset / "benchmark.json",
            "candidates": asset_root / "ocr" / "bridging" / f"{dataset}.json",
            **{source: asset_root / "answers" / source / f"{dataset}.json" for source in sources},
        }
        for dataset in ("totaltext", "ctw1500")
    }


def proposal_paths(project_root: Path, asset_root: Path, dataset: str) -> dict[str, Path]:
    primary = asset_paths(asset_root)[dataset]
    return {source: primary[source] for source in FIXED_VLM_SOURCES}


def prediction_nodes(candidate: EvidenceCandidate | None) -> list[TextNode]:
    if candidate is None:
        return []
    nodes: list[TextNode] = []
    for item in candidate.metadata.get("evidence_nodes", []):
        if isinstance(item, dict):
            nodes.append(TextNode.from_dict(item))
        elif isinstance(item, TextNode):
            nodes.append(item)
    return nodes


def candidate_index(path: Path) -> dict[str, list[TextNode]]:
    return {
        prediction.sample_id: prediction_nodes(prediction)
        for prediction in load_evidence_predictions(path)
    }


def load_proposals(paths: dict[str, Path]) -> dict[str, dict[str, AnswerProposal]]:
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing fixed VLM proposal files:\n" + "\n".join(missing))
    return {
        source: index_answer_proposals(load_vlm_answer_proposals(path))
        for source, path in paths.items()
    }


def frozen_selection_weights(thresholds: dict[str, Any]) -> dict[str, float]:
    return {
        "lambda_h": float(thresholds.get("lambda_h", 0.25)),
        "lambda_a": float(thresholds.get("lambda_a", 0.5)),
        "lambda_a_node": float(thresholds.get("lambda_a_node", 0.6)),
        "lambda_d": float(thresholds.get("lambda_d", 0.2)),
        "lambda_anchor_only_penalty": float(thresholds.get("lambda_anchor_only_penalty", 1.0)),
        "lambda_wrong_relation_penalty": float(thresholds.get("lambda_wrong_relation_penalty", 0.5)),
    }


def prediction_from_selection(sample_id: str, answer: str, selection: dict[str, Any], *, method: str) -> EvidenceCandidate:
    nodes = selection.get("nodes", [])
    return EvidenceCandidate(
        candidate_id=f"{sample_id}::{method}",
        sample_id=sample_id,
        answer=answer,
        evidence_node_ids=[node.node_id for node in nodes],
        hyperedge_ids=list(selection.get("hyperedge_ids", [])),
        metadata={"evidence_nodes": [node.to_dict() for node in nodes]},
    )
