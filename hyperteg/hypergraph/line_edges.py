from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import height_similarity, threshold, y_overlap_ratio


def build_line_hyperedges(nodes: list[TextNode], config: dict) -> list[Hyperedge]:
    y_threshold = threshold(config, "line_y_overlap_threshold", "line_grouping_y_overlap_threshold", default=0.5)
    unused = sorted(nodes, key=lambda node: (node.bbox[1] + node.bbox[3] / 2.0, node.bbox[0]))
    groups: list[list[TextNode]] = []
    while unused:
        seed = unused.pop(0)
        group = [seed]
        rest = []
        for node in unused:
            if y_overlap_ratio(seed, node) >= y_threshold and height_similarity(seed, node) >= 0.5:
                group.append(node)
            else:
                rest.append(node)
        unused = rest
        if len(group) >= 2:
            groups.append(sorted(group, key=lambda item: item.bbox[0]))
    edges: list[Hyperedge] = []
    for index, group in enumerate(groups):
        ordered = [node.node_id for node in group]
        reliability = sum(y_overlap_ratio(group[0], node) for node in group[1:]) / max(len(group) - 1, 1)
        edges.append(
            Hyperedge(
                edge_id=f"line:{index}:{'-'.join(ordered)}",
                node_ids=ordered,
                edge_type="line",
                weight=max(0.05, min(1.0, reliability)),
                metadata={"ordered_node_ids": ordered, "line_reliability": max(0.05, min(1.0, reliability)), "reliability": max(0.05, min(1.0, reliability))},
            )
        )
    return edges
