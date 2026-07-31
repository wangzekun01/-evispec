from __future__ import annotations

import re
import string
from dataclasses import dataclass, field

from hyperteg.query.task_types import (
    ATTRIBUTE_RETRIEVAL,
    COUNTING,
    EVIDENCE_SELECTION,
    REGION_READING,
    SPATIAL_RELATION,
    TASK_TYPES,
)


RELATION_ALIASES = {
    "left": ["left of", "to the left"],
    "right": ["right of", "to the right"],
    "above": ["above", "over"],
    "below": ["below", "under"],
    "nearby": ["nearby", "near", "around", "close to"],
    "same-line": ["same line", "same-line", "same row", "line with"],
}

STOPWORDS = {
    "what",
    "which",
    "where",
    "is",
    "are",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "for",
    "to",
    "text",
    "word",
    "located",
    "shown",
    "select",
    "evidence",
    "anchor",
}


@dataclass(frozen=True)
class ParsedQuery:
    raw_question: str
    task_type: str
    anchor_text: str | None = None
    relation: str | None = None
    attribute: str | None = None
    expected_evidence_count: int | None = None
    normalized_tokens: list[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    cleaned = " ".join(str(text).lower().strip().split())
    return cleaned.strip(string.punctuation + " ")


def tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", normalize_text(text)) if token and token not in STOPWORDS]


def infer_task_type(question: str) -> str:
    q = normalize_text(question)
    if q.startswith("how many") or " count " in f" {q} ":
        return COUNTING
    if any(alias in q for aliases in RELATION_ALIASES.values() for alias in aliases):
        return SPATIAL_RELATION
    if "attribute" in q or "color" in q or "price" in q:
        return ATTRIBUTE_RETRIEVAL
    if "select" in q or "evidence" in q:
        return EVIDENCE_SELECTION
    return REGION_READING


def extract_relation(question: str) -> str | None:
    # Relation words inside quoted OCR literals (for example, "COVERED")
    # must not be interpreted as query operators.
    masked = re.sub(r"'[^']*'|\"[^\"]*\"", " quoted_text ", question)
    q = normalize_text(masked)
    for relation, aliases in RELATION_ALIASES.items():
        if any(re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q) for alias in aliases):
            return relation
    return None


def extract_anchor(question: str, relation: str | None) -> str | None:
    q = normalize_text(question)
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", question)
    if quoted:
        return normalize_text(quoted[-1])
    if relation:
        for alias in RELATION_ALIASES.get(relation, []):
            if alias in q:
                tail = q.split(alias, 1)[1]
                tail = re.sub(r"^(the\s+)?(anchor\s+|word\s+|text\s+)?", "", tail).strip(" ?.")
                tokens = tokenize(tail)
                return tokens[0] if tokens else None
    match = re.search(r"(?:for|of|anchor|word)\s+([a-z0-9][a-z0-9\.\-]*)", q)
    return normalize_text(match.group(1)) if match else None


def extract_attribute(question: str) -> str | None:
    q = normalize_text(question)
    for cue in ["color", "price", "date", "total", "attribute"]:
        if cue in q:
            return cue
    return None


def extract_expected_count(question: str) -> int | None:
    q = normalize_text(question)
    match = re.search(r"\b(one|two|three|four|five|\d+)\b", q)
    if not match:
        return None
    value = match.group(1)
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    return words.get(value, int(value) if value.isdigit() else None)


def parse_query(question: str, task_type: str | None = None) -> ParsedQuery:
    selected_task = task_type if task_type in TASK_TYPES else infer_task_type(question)
    relation = extract_relation(question)
    return ParsedQuery(
        raw_question=question,
        task_type=selected_task,
        anchor_text=extract_anchor(question, relation),
        relation=relation,
        attribute=extract_attribute(question),
        expected_evidence_count=extract_expected_count(question) if selected_task == COUNTING else None,
        normalized_tokens=tokenize(question),
    )
