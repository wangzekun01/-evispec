from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import text_similarity, threshold


def build_lexical_hyperedges(nodes: list[TextNode], config: dict) -> list[Hyperedge]:
    sim_threshold = threshold(config, "text_similarity_threshold", default=0.8)
    edges: list[Hyperedge] = []
    for i, left in enumerate(nodes):
        for right in nodes[i + 1 :]:
            sim = text_similarity(left.text, right.text)
            if sim < sim_threshold:
                continue
            edges.append(
                Hyperedge(
                    edge_id=f"lex:{left.node_id}:{right.node_id}",
                    node_ids=[left.node_id, right.node_id],
                    edge_type="lexical",
                    weight=sim,
                    metadata={"text_similarity": sim, "reliability": sim, "distractor_support": True},
                )
            )
    return edges
