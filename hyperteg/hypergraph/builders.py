from __future__ import annotations

from dataclasses import dataclass

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.attribute_edges import build_attribute_hyperedges
from hyperteg.hypergraph.block_edges import build_block_hyperedges
from hyperteg.hypergraph.counting_edges import build_counting_hyperedges
from hyperteg.hypergraph.lexical_edges import build_lexical_hyperedges
from hyperteg.hypergraph.line_edges import build_line_hyperedges
from hyperteg.hypergraph.recovery_edges import build_recovery_hyperedges
from hyperteg.hypergraph.relation_edges import build_relation_hyperedges
from hyperteg.query.parser import ParsedQuery


@dataclass(frozen=True)
class TextEvidenceHypergraph:
    nodes: list[TextNode]
    hyperedges: list[Hyperedge]
    recovered_available: bool = False


def _pairwise(edge: Hyperedge) -> bool:
    return len(edge.node_ids) <= 2


def build_text_evidence_hypergraph(
    base_nodes: list[TextNode],
    query: ParsedQuery,
    thresholds: dict,
    recovered_nodes: list[TextNode] | None = None,
    flags: dict | None = None,
) -> TextEvidenceHypergraph:
    flags = flags or {}
    recovered_nodes = recovered_nodes or []
    nodes_by_id = {node.node_id: node for node in base_nodes}
    for node in recovered_nodes:
        nodes_by_id.setdefault(node.node_id, node)
    nodes = list(nodes_by_id.values())
    hyperedges: list[Hyperedge] = []
    if not flags.get("disable_relation_hyperedges"):
        hyperedges.extend(build_relation_hyperedges(nodes, query, thresholds))
    if not flags.get("disable_line_hyperedges"):
        hyperedges.extend(build_line_hyperedges(nodes, thresholds))
    if not flags.get("disable_block_hyperedges"):
        hyperedges.extend(build_block_hyperedges(nodes, thresholds))
    if not flags.get("disable_lexical_hyperedges"):
        hyperedges.extend(build_lexical_hyperedges(nodes, thresholds))
    if not flags.get("disable_attribute_hyperedges"):
        hyperedges.extend(build_attribute_hyperedges(nodes, query))
    if recovered_nodes and not flags.get("disable_recovery_hyperedges"):
        hyperedges.extend(build_recovery_hyperedges(base_nodes, recovered_nodes, thresholds))
    if not flags.get("disable_counting_hyperedges"):
        hyperedges.extend(build_counting_hyperedges(nodes, query))
    if flags.get("pairwise_only"):
        hyperedges = [edge for edge in hyperedges if _pairwise(edge)]
    return TextEvidenceHypergraph(nodes=nodes, hyperedges=hyperedges, recovered_available=bool(recovered_nodes))
