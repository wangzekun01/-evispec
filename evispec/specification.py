"""Map a question to the active evidence requirement."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

DIRECTIONS = {
    "left": ("left of", "to the left", "left side", "left-hand side", "west of"),
    "right": ("right of", "to the right", "right side", "right-hand side", "east of"),
    "above": ("above", "over", "north of"),
    "below": ("below", "beneath", "underneath", "under", "south of"),
}
ATTRIBUTES = {
    "longest": ("longest", "most characters", "greatest number of characters"),
    "shortest": ("shortest", "fewest characters", "smallest number of characters"),
    "digits": ("digit", "numeric", "numeral"),
    "largest_area": ("area", "spatial footprint", "bounding region"),
}
LOCALIZATION = re.compile(
    r"\b(?:which text box|which text contains|select|evidence|locate the text box|"
    r"where in the image|point out the image region|text box that displays|"
    r"can the inscription)\b"
)
COUNTING = re.compile(
    r"\bhow many\b|^(?:please )?count\b|"
    r"^(?:give|provide|report|state)\b.*\b(?:number|count)\b|"
    r"^what is the (?:total )?(?:number|count)\b"
)
NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()


@dataclass(frozen=True)
class Specification:
    requirement: str
    relation: Optional[str] = None
    anchor: Optional[str] = None
    literal: Optional[str] = None
    attribute: Optional[str] = None
    minimum: int = 1
    maximum: int = 1


def normalize(text: str) -> str:
    """Normalize the reference and proposed answers for exact match."""
    return " ".join(text.lower().split()).strip(string.punctuation + " ")


def normalize_ocr(text: str) -> str:
    """Strip boundary punctuation before collapsing OCR whitespace."""
    return " ".join(text.lower().strip().strip(string.punctuation + " ").split())


def parse_count(answer: str) -> Optional[int]:
    text = normalize_ocr(answer)
    numeral = re.search(r"\b\d+\b", text)
    if numeral:
        return int(numeral.group())
    return next((NUMBER_WORDS.index(w) for w in text.split() if w in NUMBER_WORDS), None)


@lru_cache(maxsize=2048)
def interpret(question: str) -> Specification:
    """Resolve competing cues in order of precedence, using the question alone."""
    q = " ".join(question.lower().split())
    quoted = re.findall(r"""['"]([^'"]+)['"]""", question)
    if quoted:
        masked = normalize(re.sub(r"'[^']*'|\"[^\"]*\"", " quoted_text ", q))
        for relation, cues in DIRECTIONS.items():
            if any(re.search(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", masked)
                   for cue in cues):
                return Specification("spatial_relation", relation=relation, anchor=normalize(quoted[-1]))

    attribute = next((a for a, cues in ATTRIBUTES.items() if any(c in q for c in cues)), None)
    if COUNTING.search(q):
        size = re.search(r"\b(one|two|three|four|five|\d+)\b", normalize(q))
        count = parse_count(size.group()) if size else None
        return Specification(
            "counting", attribute="digits" if attribute == "digits" else None,
            minimum=count if count is not None else 1,
            maximum=count if count is not None else 20,
        )
    if LOCALIZATION.search(q):
        literal = next((" ".join(v.split()) for v in quoted if v.strip()), None)
        return Specification("evidence_selection", literal=literal)
    if attribute:
        return Specification("attribute_retrieval", attribute=attribute)
    return Specification("region_reading")
