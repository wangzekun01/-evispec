from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import center, distance, node_matches_text
from hyperteg.query.parser import ParsedQuery


def _relation_margin(anchor: TextNode, target: TextNode, relation: str | None) -> float:
    ax, ay = center(anchor)
    tx, ty = center(target)
    if relation == "right":
        return tx - ax
    if relation == "left":
        return ax - tx
    if relation == "below":
        return ty - ay
    if relation == "above":
        return ay - ty
    if relation == "same-line":
        return max(0.0, min(anchor.bbox[3], target.bbox[3]) - abs(ty - ay))
    return max(0.0, 1000.0 - distance(anchor, target))


def build_relation_hyperedges(nodes: list[TextNode], query: ParsedQuery, config: dict) -> list[Hyperedge]:
    relation = query.relation or "nearby"
    anchors = [node for node in nodes if node_matches_text(node, query.anchor_text)] if query.anchor_text else nodes
    if not anchors:
        anchors = nodes
    edges: list[Hyperedge] = []
    for anchor in anchors:
        for target in nodes:
            if target.node_id == anchor.node_id:
                continue
            margin = _relation_margin(anchor, target, relation)
            if margin <= 0:
                continue
            dist = distance(anchor, target)
            reliability = max(0.05, min(1.0, margin / max(dist, 1.0)))
            edges.append(
                Hyperedge(
                    edge_id=f"rel:{relation}:{anchor.node_id}:{target.node_id}",
                    node_ids=[anchor.node_id, target.node_id],
                    edge_type="relation",
                    weight=reliability,
                    metadata={
                        "relation_type": relation,
                        "anchor_node_id": anchor.node_id,
                        "target_node_id": target.node_id,
                        "geometric_margin": margin,
                        "distance": dist,
                        "reliability": reliability,
                    },
                )
            )
    return edges
