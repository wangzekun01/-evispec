from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import area, distance, threshold


def build_block_hyperedges(nodes: list[TextNode], config: dict) -> list[Hyperedge]:
    distance_threshold = threshold(config, "block_distance_threshold", "block_grouping_distance_threshold", default=80.0)
    edges: list[Hyperedge] = []
    seen: set[tuple[str, ...]] = set()
    for seed in nodes:
        group = [node for node in nodes if node.node_id == seed.node_id or distance(seed, node) <= distance_threshold]
        if len(group) < 2:
            continue
        ordered = tuple(sorted(node.node_id for node in group))
        if ordered in seen:
            continue
        seen.add(ordered)
        avg_distance = sum(distance(group[i], group[j]) for i in range(len(group)) for j in range(i + 1, len(group))) / max(len(group) * (len(group) - 1) / 2, 1)
        areas = [area(node) for node in group]
        scale_similarity = min(areas) / max(max(areas), 1e-6)
        compactness = max(0.0, 1.0 - avg_distance / max(distance_threshold, 1.0))
        reliability = max(0.05, min(1.0, 0.6 * compactness + 0.4 * scale_similarity))
        edges.append(
            Hyperedge(
                edge_id=f"block:{len(edges)}:{'-'.join(ordered)}",
                node_ids=list(ordered),
                edge_type="block",
                weight=reliability,
                metadata={"compactness": compactness, "scale_similarity": scale_similarity, "reliability": reliability},
            )
        )
    return edges
