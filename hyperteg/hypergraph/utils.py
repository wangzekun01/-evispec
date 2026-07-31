from __future__ import annotations

import math
import string

from hyperteg.data.schema import TextNode


def threshold(config: dict, *names: str, default: float) -> float:
    for name in names:
        value = config.get(name)
        if value is not None:
            return float(value)
    return float(default)


def center(node: TextNode) -> tuple[float, float]:
    x, y, w, h = node.bbox
    return x + w / 2.0, y + h / 2.0


def area(node: TextNode) -> float:
    return max(0.0, node.bbox[2]) * max(0.0, node.bbox[3])


def distance(a: TextNode, b: TextNode) -> float:
    ax, ay = center(a)
    bx, by = center(b)
    return math.hypot(ax - bx, ay - by)


def y_overlap_ratio(a: TextNode, b: TextNode) -> float:
    ay1, ay2 = a.bbox[1], a.bbox[1] + a.bbox[3]
    by1, by2 = b.bbox[1], b.bbox[1] + b.bbox[3]
    inter = max(0.0, min(ay2, by2) - max(ay1, by1))
    denom = max(min(a.bbox[3], b.bbox[3]), 1e-6)
    return inter / denom


def height_similarity(a: TextNode, b: TextNode) -> float:
    denom = max(a.bbox[3], b.bbox[3], 1e-6)
    return 1.0 - abs(a.bbox[3] - b.bbox[3]) / denom


def bbox_iou(a: TextNode, b: TextNode) -> float:
    ax, ay, aw, ah = a.bbox
    bx, by, bw, bh = b.bbox
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def normalize_text(text: str) -> str:
    return " ".join(str(text).lower().strip().strip(string.punctuation + " ").split())


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def text_similarity(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        return min(len(na), len(nb)) / max(len(na), len(nb))
    denom = max(len(na), len(nb), 1)
    edit_sim = max(0.0, 1.0 - edit_distance(na, nb) / denom)
    tokens_a = set(na.split())
    tokens_b = set(nb.split())
    token_sim = len(tokens_a & tokens_b) / len(tokens_a | tokens_b) if tokens_a | tokens_b else 0.0
    return max(edit_sim, token_sim)


def node_matches_text(node: TextNode, text: str | None, min_similarity: float = 0.6) -> bool:
    if not text:
        return False
    return text_similarity(node.text, text) >= min_similarity or normalize_text(text) in normalize_text(node.text)
