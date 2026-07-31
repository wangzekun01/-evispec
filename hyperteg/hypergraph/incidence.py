from __future__ import annotations

from collections import defaultdict

from hyperteg.data.schema import Hyperedge, TextNode


def hyperedges_by_node(hyperedges: list[Hyperedge]) -> dict[str, list[Hyperedge]]:
    mapping: dict[str, list[Hyperedge]] = defaultdict(list)
    for edge in hyperedges:
        for node_id in edge.node_ids:
            mapping[node_id].append(edge)
    return dict(mapping)


def covered_hyperedges(selected_nodes: list[TextNode], hyperedges: list[Hyperedge]) -> list[Hyperedge]:
    selected_ids = {node.node_id for node in selected_nodes}
    return [edge for edge in hyperedges if set(edge.node_ids).issubset(selected_ids)]
