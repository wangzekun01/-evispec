from __future__ import annotations

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import bbox_iou, text_similarity, threshold


def build_recovery_hyperedges(base_nodes: list[TextNode], recovered_nodes: list[TextNode], config: dict) -> list[Hyperedge]:
    iou_threshold = threshold(config, "box_iou_threshold", default=0.5)
    sim_threshold = threshold(config, "text_similarity_threshold", default=0.8)
    edges: list[Hyperedge] = []
    matched_recovered: set[str] = set()
    for base in base_nodes:
        best = None
        best_score = 0.0
        best_iou = 0.0
        best_sim = 0.0
        for recovered in recovered_nodes:
            iou = bbox_iou(base, recovered)
            sim = text_similarity(base.text, recovered.text)
            score = 0.5 * iou + 0.5 * sim
            if iou >= iou_threshold and sim >= sim_threshold and score > best_score:
                best = recovered
                best_score = score
                best_iou = iou
                best_sim = sim
        if best is not None:
            matched_recovered.add(best.node_id)
            edges.append(
                Hyperedge(
                    edge_id=f"rec:{base.node_id}:{best.node_id}",
                    node_ids=[base.node_id, best.node_id],
                    edge_type="recovery",
                    weight=best_score,
                    metadata={
                        "base_node_id": base.node_id,
                        "recovered_node_id": best.node_id,
                        "match_score": best_score,
                        "box_iou": best_iou,
                        "text_similarity": best_sim,
                        "recovered_only": False,
                        "reliability": best_score,
                    },
                )
            )
    for recovered in recovered_nodes:
        if recovered.node_id in matched_recovered:
            continue
        reliability = min(0.5, float(recovered.confidence or 0.25))
        edges.append(
            Hyperedge(
                edge_id=f"rec_only:{recovered.node_id}",
                node_ids=[recovered.node_id],
                edge_type="recovery",
                weight=reliability,
                metadata={
                    "base_node_id": None,
                    "recovered_node_id": recovered.node_id,
                    "match_score": reliability,
                    "recovered_only": True,
                    "reliability": reliability,
                },
            )
        )
    return edges
