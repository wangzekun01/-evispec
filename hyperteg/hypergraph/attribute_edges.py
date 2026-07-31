from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import area, normalize_text
from hyperteg.query.parser import ParsedQuery


def attribute_candidates(nodes: list[TextNode], attribute: str | None) -> list[TextNode]:
    """Return OCR nodes admissible under a question-derived attribute constraint."""
    nonempty = [node for node in nodes if normalize_text(node.text)]
    if not nonempty or not attribute:
        return []
    if attribute == "longest":
        optimum = max(len(normalize_text(node.text)) for node in nonempty)
        return [node for node in nonempty if len(normalize_text(node.text)) == optimum]
    if attribute == "shortest":
        optimum = min(len(normalize_text(node.text)) for node in nonempty)
        return [node for node in nonempty if len(normalize_text(node.text)) == optimum]
    if attribute == "largest_area":
        optimum = max(area(node) for node in nonempty)
        return [node for node in nonempty if area(node) == optimum]
    if attribute == "digits":
        return [node for node in nonempty if any(character.isdigit() for character in node.text)]
    return []


def build_attribute_hyperedges(nodes: list[TextNode], query: ParsedQuery) -> list[Hyperedge]:
    """Encode active unary attribute constraints in the evidence graph."""
    if query.task_type != "attribute_retrieval" or not query.attribute:
        return []
    candidates = attribute_candidates(nodes, query.attribute)
    return [
        Hyperedge(
            edge_id=f"attribute:{query.attribute}:{node.node_id}",
            node_ids=[node.node_id],
            edge_type="attribute_constraint",
            weight=1.0,
            metadata={
                "attribute": query.attribute,
                "reliability": 1.0,
                "query_conditioned": True,
            },
        )
        for node in candidates
    ]
