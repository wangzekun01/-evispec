from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import text_similarity
from hyperteg.query.parser import ParsedQuery


QUERY_COMPATIBLE_TYPES = {
    "region_reading": {"line", "block", "lexical"},
    "spatial_relation": {"relation", "line", "block", "recovery"},
    "attribute_retrieval": {"attribute_constraint", "relation", "line", "block", "lexical", "recovery"},
    "counting": {"counting", "line", "block", "lexical"},
    "evidence_selection": {"counting", "line", "block", "relation", "recovery"},
}


def hyperedge_activation(
    edge: Hyperedge,
    query: ParsedQuery,
    selected_nodes: list[TextNode] | None = None,
    *,
    candidate_answer: str | None = None,
) -> float:
    compatible = QUERY_COMPATIBLE_TYPES.get(query.task_type, set())
    if edge.edge_type not in compatible:
        return 0.0
    if edge.edge_type == "relation" and query.relation and edge.metadata.get("relation_type") not in {query.relation, "nearby"}:
        return 0.0
    if selected_nodes is not None:
        selected_ids = {node.node_id for node in selected_nodes}
        if not set(edge.node_ids).issubset(selected_ids):
            return 0.0
    reliability = float(edge.metadata.get("reliability", edge.weight))
    if candidate_answer and selected_nodes is not None:
        selected_by_id = {node.node_id: node for node in selected_nodes}
        edge_nodes = [selected_by_id[node_id] for node_id in edge.node_ids if node_id in selected_by_id]
        if edge_nodes:
            answer_support = max(text_similarity(candidate_answer, node.text) for node in edge_nodes)
            reliability = max(reliability, 0.5 * reliability + 0.5 * answer_support)
    return max(0.0, min(1.0, reliability))
