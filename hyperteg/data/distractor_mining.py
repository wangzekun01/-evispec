from __future__ import annotations

from collections import Counter

from hyperteg.data.schema import TextEvidenceSample, TextNode
from hyperteg.hypergraph.utils import bbox_iou, distance, node_matches_text, normalize_text, text_similarity, y_overlap_ratio
from hyperteg.query.parser import ParsedQuery


def _is_gt_covered(node: TextNode, sample: TextEvidenceSample) -> bool:
    return any(bbox_iou(node, gt) >= 0.5 for gt in sample.evidence_nodes)


def mine_distractors(sample: TextEvidenceSample, candidates: list[TextNode], query: ParsedQuery) -> dict[str, list[str]]:
    anchor_candidates = [node.node_id for node in candidates if node_matches_text(node, query.anchor_text) or any(token in normalize_text(node.text) for token in query.normalized_tokens)]
    gt_like = [node for node in candidates if _is_gt_covered(node, sample)]
    anchors = [node for node in candidates if node.node_id in anchor_candidates] or gt_like or candidates[:1]
    nearby: set[str] = set()
    same_line: set[str] = set()
    lexical: set[str] = set()
    high_conf_wrong: set[str] = set()
    for node in candidates:
        if _is_gt_covered(node, sample):
            continue
        if any(distance(node, anchor) <= 80 for anchor in anchors):
            nearby.add(node.node_id)
        if any(y_overlap_ratio(node, anchor) >= 0.5 for anchor in anchors):
            same_line.add(node.node_id)
        if any(text_similarity(node.text, gt.text) >= 0.6 for gt in sample.evidence_nodes):
            lexical.add(node.node_id)
        if (node.confidence or 0.0) >= 0.85:
            high_conf_wrong.add(node.node_id)
    counts = Counter(normalize_text(node.text) for node in candidates if normalize_text(node.text))
    repeated = [node.node_id for node in candidates if counts[normalize_text(node.text)] > 1 and not _is_gt_covered(node, sample)]
    return {
        "anchor_candidates": sorted(set(anchor_candidates)),
        "nearby_distractors": sorted(nearby),
        "same_line_distractors": sorted(same_line),
        "lexically_similar_distractors": sorted(lexical),
        "repeated_text_distractors": sorted(repeated),
        "high_confidence_wrong_candidates": sorted(high_conf_wrong),
    }
