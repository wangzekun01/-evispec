from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.scoring.hyperedge_score import hyperedge_activation
from hyperteg.scoring.node_score import answer_relevance, node_score
from hyperteg.hypergraph.utils import node_matches_text
from hyperteg.query.parser import ParsedQuery


def query_relevance_sum(selected_nodes: list[TextNode], query: ParsedQuery, weights: dict | None = None) -> float:
    return sum(node_score(node, query, weights=weights) for node in selected_nodes)


def answer_relevance_sum(selected_nodes: list[TextNode], candidate_answer: str | None) -> float:
    return sum(answer_relevance(candidate_answer, node) for node in selected_nodes)


def relevance_sum(selected_nodes: list[TextNode], query: ParsedQuery) -> float:
    return query_relevance_sum(selected_nodes, query)


def higher_order_consistency(
    selected_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    candidate_answer: str | None = None,
) -> float:
    return sum(hyperedge_activation(edge, query, selected_nodes, candidate_answer=candidate_answer) for edge in hyperedges)


def distractor_penalty(
    selected_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    candidate_answer: str | None = None,
    weights: dict | None = None,
) -> float:
    weights = weights or {}
    selected_ids = {node.node_id for node in selected_nodes}
    penalty = 0.0
    for edge in hyperedges:
        if edge.edge_type != "lexical":
            continue
        overlap = len(selected_ids.intersection(edge.node_ids))
        if overlap == 1:
            penalty += float(edge.metadata.get("text_similarity", edge.weight)) * 0.5
    if query.task_type == "spatial_relation" and selected_nodes:
        anchor_nodes = [node for node in selected_nodes if node_matches_text(node, query.anchor_text)]
        if anchor_nodes and len(anchor_nodes) == len(selected_nodes):
            penalty += float(weights.get("lambda_anchor_only_penalty", 1.0))
    if query.task_type == "spatial_relation" and len(selected_nodes) > 1:
        has_relation_support = any(
            edge.edge_type == "relation" and set(edge.node_ids).issubset(selected_ids) and hyperedge_activation(edge, query, selected_nodes, candidate_answer=candidate_answer) > 0
            for edge in hyperedges
        )
        if not has_relation_support:
            penalty += float(weights.get("lambda_wrong_relation_penalty", 0.5))
    expected_size = weights.get("expected_evidence_cardinality")
    if expected_size is not None:
        penalty += float(weights.get("lambda_cardinality", 0.0)) * abs(len(selected_nodes) - int(expected_size))
    return penalty


def evidence_objective(
    selected_nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    weights: dict | None = None,
    *,
    candidate_answer: str | None = None,
) -> dict[str, float]:
    weights = weights or {}
    lambda_h = float(weights.get("lambda_h", 0.5))
    lambda_a = float(weights.get("lambda_a", 1.0))
    lambda_d = float(weights.get("lambda_d", 0.2))
    r_q_value = query_relevance_sum(selected_nodes, query, weights)
    r_a_value = answer_relevance_sum(selected_nodes, candidate_answer)
    c_value = higher_order_consistency(selected_nodes, query, hyperedges, candidate_answer=candidate_answer)
    d_value = distractor_penalty(selected_nodes, query, hyperedges, candidate_answer=candidate_answer, weights=weights)
    r_value = r_q_value + lambda_a * r_a_value
    return {
        "R": r_value,
        "R_q": r_q_value,
        "R_a": r_a_value,
        "C_H": c_value,
        "D": d_value,
        "J_H": r_value + lambda_h * c_value - lambda_d * d_value,
    }


def support_count(selected_nodes: list[TextNode], query: ParsedQuery, hyperedges: list[Hyperedge], gamma: float = 0.5) -> int:
    return sum(1 for edge in hyperedges if hyperedge_activation(edge, query, selected_nodes) >= gamma)
