from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import text_similarity
from hyperteg.query.parser import ParsedQuery
from hyperteg.scoring.evidence_objective import evidence_objective, support_count


def top_confidence_select(nodes: list[TextNode], *, k: int = 1) -> list[TextNode]:
    return sorted(nodes, key=lambda node: float(node.confidence) if node.confidence is not None else 0.0, reverse=True)[: max(k, 1)]


def lexical_answer_select(nodes: list[TextNode], candidate_answer: str | None, *, k: int = 1) -> list[TextNode]:
    return sorted(
        nodes,
        key=lambda node: (text_similarity(candidate_answer or "", node.text), float(node.confidence) if node.confidence is not None else 0.0),
        reverse=True,
    )[: max(k, 1)]


def package_selection(
    nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    *,
    selected_nodes: list[TextNode],
    weights: dict | None = None,
    gamma_h: float = 0.5,
    candidate_answer: str | None = None,
) -> dict:
    objective = evidence_objective(selected_nodes, query, hyperedges, weights, candidate_answer=candidate_answer)
    objective["M_H"] = float(support_count(selected_nodes, query, hyperedges, gamma=gamma_h))
    selected_ids = {node.node_id for node in selected_nodes}
    selected_edges = [edge for edge in hyperedges if set(edge.node_ids).issubset(selected_ids)]
    return {
        "nodes": selected_nodes,
        "node_ids": [node.node_id for node in selected_nodes],
        "hyperedges": selected_edges,
        "hyperedge_ids": [edge.edge_id for edge in selected_edges],
        "objective": objective,
    }
