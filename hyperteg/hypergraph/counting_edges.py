from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.attribute_edges import attribute_candidates
from hyperteg.hypergraph.utils import normalize_text
from hyperteg.query.parser import ParsedQuery


def build_counting_hyperedges(nodes: list[TextNode], query: ParsedQuery) -> list[Hyperedge]:
    """Build the admissible evidence set specified by a cardinal query."""
    if query.task_type != "counting":
        return []
    predicate = query.attribute if query.attribute == "digits" else None
    candidates = attribute_candidates(nodes, predicate) if predicate else [
        node for node in nodes if normalize_text(node.text)
    ]
    used_empty_fallback = False
    if predicate and not candidates:
        candidates = [node for node in nodes if normalize_text(node.text)]
        used_empty_fallback = True
    if not candidates:
        return []
    reliability = 0.25 if used_empty_fallback else 1.0
    return [
        Hyperedge(
            edge_id=f"count:{predicate or 'all_readable'}:{len(candidates)}",
            node_ids=[node.node_id for node in candidates],
            edge_type="counting",
            weight=reliability,
            metadata={
                "predicate": "contains_digits" if predicate == "digits" else "all_readable_text",
                "expected_evidence_count": query.expected_evidence_count,
                "weak": used_empty_fallback,
                "empty_predicate_fallback": used_empty_fallback,
                "query_conditioned": True,
                "reliability": reliability,
            },
        )
    ]
