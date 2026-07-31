from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import node_matches_text, normalize_text, text_similarity
from hyperteg.query.parser import ParsedQuery
from hyperteg.scoring.hyperedge_score import QUERY_COMPATIBLE_TYPES, hyperedge_activation


SUPPORTED = "supported"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"
ANSWER_EVIDENCE_MISMATCH = "answer_evidence_mismatch"
AMBIGUOUS_EVIDENCE = "ambiguous_evidence"
NO_READABLE_EVIDENCE = "no_readable_evidence"


_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


@dataclass(frozen=True)
class VerificationScore:
    score: float
    answer_text_consistency: float
    relation_satisfaction: float | None
    set_completeness: float | None
    evidence_coverage: float
    ambiguity_penalty: float

    def to_dict(self) -> dict[str, float | None]:
        return {
            "score": self.score,
            "answer_text_consistency": self.answer_text_consistency,
            "relation_satisfaction": self.relation_satisfaction,
            "set_completeness": self.set_completeness,
            "evidence_coverage": self.evidence_coverage,
            "ambiguity_penalty": self.ambiguity_penalty,
        }


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def parse_count(text: str | None) -> int | None:
    normalized = normalize_text(text or "")
    match = re.search(r"\b\d+\b", normalized)
    if match:
        return int(match.group(0))
    for token in normalized.split():
        if token in _NUMBER_WORDS:
            return _NUMBER_WORDS[token]
    return None


def _cardinality_agreement(expected: int | None, observed: int) -> float:
    if expected is None:
        return 0.0
    denominator = max(expected, observed, 1)
    return _clip(1.0 - abs(expected - observed) / denominator)


def answer_text_consistency(answer: str, selected_nodes: list[TextNode], query: ParsedQuery) -> float:
    if not normalize_text(answer) or not selected_nodes:
        return 0.0
    if query.task_type == "counting":
        return _cardinality_agreement(parse_count(answer), len(selected_nodes))
    return max(text_similarity(answer, node.text) for node in selected_nodes)


def relation_satisfaction(
    answer: str,
    selected_nodes: list[TextNode],
    candidate_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
) -> float | None:
    if query.task_type != "spatial_relation":
        return None
    if not selected_nodes or not query.relation or not query.anchor_text:
        return 0.0
    selected_ids = {node.node_id for node in selected_nodes}
    by_id = {node.node_id: node for node in candidate_nodes}
    best = 0.0
    for edge in hyperedges:
        if edge.edge_type != "relation" or edge.metadata.get("relation_type") != query.relation:
            continue
        anchor = by_id.get(str(edge.metadata.get("anchor_node_id", "")))
        target = by_id.get(str(edge.metadata.get("target_node_id", "")))
        if anchor is None or target is None or target.node_id not in selected_ids:
            continue
        if not node_matches_text(anchor, query.anchor_text):
            continue
        reliability = float(edge.metadata.get("reliability", edge.weight))
        best = max(best, _clip(reliability) * text_similarity(answer, target.text))
    return _clip(best)


def _is_set_query(query: ParsedQuery) -> bool:
    return query.task_type == "counting" or (
        query.expected_evidence_count is not None and query.expected_evidence_count > 1
    )


def set_completeness(
    answer: str,
    selected_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
) -> float | None:
    if not _is_set_query(query):
        return None
    if query.task_type == "counting":
        return _cardinality_agreement(parse_count(answer), len(selected_nodes))
    selected_ids = {node.node_id for node in selected_nodes}
    expected = query.expected_evidence_count
    if expected is not None:
        return _cardinality_agreement(expected, len(selected_nodes))
    compatible_edges = [
        edge
        for edge in hyperedges
        if edge.edge_type in {"counting", "line", "block"} and edge.node_ids
    ]
    if not compatible_edges:
        return 0.0
    return max(len(selected_ids.intersection(edge.node_ids)) / len(edge.node_ids) for edge in compatible_edges)


def evidence_coverage(
    selected_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
) -> float:
    if not selected_nodes:
        return 0.0
    nonempty = sum(bool(normalize_text(node.text)) for node in selected_nodes) / len(selected_nodes)
    compatible = QUERY_COMPATIBLE_TYPES.get(query.task_type, set())
    active_node_ids: set[str] = set()
    for edge in hyperedges:
        if edge.edge_type not in compatible:
            continue
        if hyperedge_activation(edge, query) > 0.0:
            active_node_ids.update(edge.node_ids)
    if active_node_ids:
        structural = sum(node.node_id in active_node_ids for node in selected_nodes) / len(selected_nodes)
    else:
        structural = 1.0
    return _clip(0.5 * nonempty + 0.5 * structural)


def ambiguity_penalty(
    answer: str,
    selected_nodes: list[TextNode],
    candidate_nodes: list[TextNode],
    query: ParsedQuery,
    *,
    relation_score: float | None,
    set_score: float | None,
    objective: dict[str, Any] | None = None,
) -> float:
    if not normalize_text(answer) or not candidate_nodes:
        return 0.0
    if query.task_type == "counting":
        raw = 0.0
    else:
        similarities = sorted((text_similarity(answer, node.text) for node in candidate_nodes), reverse=True)
        answer_like = sum(score >= 0.8 for score in similarities)
        duplicate_penalty = (answer_like - 1) / answer_like if answer_like > 1 else 0.0
        margin_penalty = 1.0 - (similarities[0] - similarities[1]) if len(similarities) > 1 else 0.0
        raw = max(duplicate_penalty, margin_penalty if answer_like > 1 else 0.0)
    distractor = 0.0
    if objective:
        value = max(0.0, float(objective.get("D", 0.0)))
        distractor = value / (1.0 + value)
    resolution = max(relation_score or 0.0, set_score or 0.0)
    residual = max(raw, distractor) * (1.0 - 0.75 * resolution)
    if not selected_nodes:
        residual = max(residual, 0.5)
    return _clip(residual)


def structured_verification_score(
    answer: str,
    selected_nodes: list[TextNode],
    candidate_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    *,
    objective: dict[str, Any] | None = None,
) -> VerificationScore:
    answer_score = answer_text_consistency(answer, selected_nodes, query)
    relation_score = relation_satisfaction(answer, selected_nodes, candidate_nodes, query, hyperedges)
    set_score = set_completeness(answer, selected_nodes, query, hyperedges)
    coverage_score = evidence_coverage(selected_nodes, query, hyperedges)
    ambiguity = ambiguity_penalty(
        answer,
        selected_nodes,
        candidate_nodes,
        query,
        relation_score=relation_score,
        set_score=set_score,
        objective=objective,
    )

    if query.task_type == "spatial_relation":
        positive = 0.35 * answer_score + 0.45 * float(relation_score or 0.0) + 0.20 * coverage_score
    elif _is_set_query(query):
        positive = 0.25 * answer_score + 0.50 * float(set_score or 0.0) + 0.25 * coverage_score
    else:
        positive = 0.70 * answer_score + 0.30 * coverage_score
    score = _clip(positive - 0.25 * ambiguity)
    return VerificationScore(
        score=score,
        answer_text_consistency=answer_score,
        relation_satisfaction=relation_score,
        set_completeness=set_score,
        evidence_coverage=coverage_score,
        ambiguity_penalty=ambiguity,
    )


def classify_deployment_state(
    answer: str,
    candidate_nodes: list[TextNode],
    selected_nodes: list[TextNode],
    query: ParsedQuery,
    score: VerificationScore,
    *,
    support_threshold: float,
    mismatch_threshold: float = 0.5,
    ambiguity_threshold: float = 0.5,
) -> str:
    if not candidate_nodes:
        return NO_READABLE_EVIDENCE
    if not normalize_text(answer) or not selected_nodes:
        return INSUFFICIENT_EVIDENCE
    if query.task_type == "spatial_relation" and float(score.relation_satisfaction or 0.0) < mismatch_threshold:
        return ANSWER_EVIDENCE_MISMATCH
    if _is_set_query(query) and float(score.set_completeness or 0.0) < mismatch_threshold:
        return ANSWER_EVIDENCE_MISMATCH
    if not _is_set_query(query) and query.task_type != "spatial_relation" and score.answer_text_consistency < mismatch_threshold:
        return ANSWER_EVIDENCE_MISMATCH
    if score.ambiguity_penalty >= ambiguity_threshold:
        return AMBIGUOUS_EVIDENCE
    if score.score >= support_threshold:
        return SUPPORTED
    return INSUFFICIENT_EVIDENCE
