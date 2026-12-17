"""Construct evidence from an ordered OCR pool and check the fixed answer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import hypot, isfinite
from typing import Iterable, Mapping, Tuple

from .specification import interpret, normalize_ocr, parse_count


@dataclass(frozen=True)
class Region:
    id: str
    text: str
    bbox: Tuple[float, float, float, float]
    confidence: float

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return x1 + (x2 - x1) / 2, y1 + (y2 - y1) / 2

    @property
    def area(self):
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


def _regions(candidates):
    nodes = {}
    for candidate in candidates:
        box = tuple(map(float, candidate["bbox"]))
        if (len(box) != 4 or not all(map(isfinite, box))
                or box[0] > box[2] or box[1] > box[3]):
            raise ValueError("Expected finite [x1, y1, x2, y2] coordinates")
        key = candidate["id"]
        if key in nodes:
            raise ValueError(f"Duplicate OCR identifier {key!r}")
        nodes[key] = Region(key, candidate["text"], box, float(candidate.get("confidence") or 0))
    return list(nodes.values())


@lru_cache(maxsize=65536)
def similarity(left: str, right: str) -> float:
    """Maximum of normalized edit similarity and token Jaccard similarity."""
    a, b = normalize_ocr(left), normalize_ocr(right)
    if a == b:
        return 1.0
    if len(a) < len(b):
        a, b = b, a
    if b in a:
        return len(b) / len(a)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    tokens_a, tokens_b = set(a.split()), set(b.split())
    return max(1 - previous[-1] / len(a), len(tokens_a & tokens_b) / len(tokens_a | tokens_b))


def _match(nodes, text):
    if not nodes:
        return []
    return [max(nodes, key=lambda n: (similarity(text, n.text), n.confidence))]


def _filter(readable, attribute):
    if not attribute or not readable:
        return readable
    if attribute == "digits":
        return [n for n in readable if any(c.isdigit() for c in n.text)]
    measure = (lambda n: n.area) if attribute == "largest_area" else (lambda n: len(normalize_ocr(n.text)))
    optimum = (min if attribute == "shortest" else max)(map(measure, readable))
    return [n for n in readable if measure(n) == optimum]


def _spatial_pair(nodes, spec):
    """Rank admissible pairs without consulting the answer. Ties keep OCR order."""
    if not spec.anchor:
        return None
    pairs = []
    for anchor in nodes:
        ax, ay = anchor.center
        for target in nodes:
            tx, ty = target.center
            dx, dy = tx - ax, ty - ay
            margin = {"right": dx, "left": -dx, "above": -dy, "below": dy}[spec.relation]
            if margin <= 0:
                continue
            distance = hypot(dx, dy)
            direction = min(1.0, margin / max(distance, 1.0))
            pairs.append((anchor, target, direction, distance))
    if not pairs:
        return None
    farthest = max(pair[3] for pair in pairs)

    def compatibility(pair):
        anchor, _, direction, distance = pair
        proximity = 1 - distance / farthest
        return (similarity(spec.anchor, anchor.text) + direction + proximity) / 3

    return max(pairs, key=compatibility)


def verify(question: str, answer: str, candidates: Iterable[Mapping], *, threshold: float = 0.80) -> dict:
    """Verify a fixed answer given ordered OCR records with id, text and xyxy bbox.

    Confidence is optional. The selected IDs include diagnostic fallback boxes
    when a structural requirement cannot be met. Such cases cannot be accepted.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    spec = interpret(question)
    nodes = _regions(candidates)
    readable = [n for n in nodes if normalize_ocr(n.text)]
    feasible = bool(readable)
    anchor_id = None
    relation_score = 0.0

    if spec.requirement == "spatial_relation":
        pair = _spatial_pair(nodes, spec)
        if pair:
            anchor, target, direction, _ = pair
            selected = [target]
            anchor_id = anchor.id
            relation_score = direction * similarity(spec.anchor, anchor.text)
        else:
            selected = _match(nodes, answer)
            feasible = False
    elif spec.requirement == "counting":
        members = _filter(readable, spec.attribute)
        feasible = feasible and len(members) >= spec.minimum
        pool = (members or readable) if spec.attribute else nodes
        selected = sorted(pool, key=lambda n: n.confidence, reverse=True)[:max(1, spec.maximum)]
    elif spec.requirement == "attribute_retrieval":
        eligible = _filter(readable, spec.attribute)
        feasible = bool(eligible)
        selected = _match(eligible or nodes, answer)
    else:
        selected = _match(nodes, spec.literal or answer)

    if spec.requirement == "counting":
        count = parse_count(answer)
        size = len(selected)
        score = 0.0 if count is None else 1 - abs(count - size) / max(count, size, 1)
        agrees = count == size
    else:
        score = similarity(answer, selected[0].text) if selected and normalize_ocr(answer) else 0.0
        if spec.requirement == "spatial_relation":
            score = (score + relation_score) / 2
        agrees = score >= threshold

    if not readable:
        state = "no_readable_evidence"
    elif not feasible or not selected:
        state = "insufficient_evidence"
    elif agrees:
        state = "supported"
    else:
        state = "answer_evidence_mismatch"
    return {
        "selected_ids": [n.id for n in selected],
        "anchor_id": anchor_id,
        "score": score,
        "state": state,
        "specification": asdict(spec),
    }
