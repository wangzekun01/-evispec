from __future__ import annotations

import re
import math
from collections import Counter, defaultdict
from typing import Iterable

from hyperteg.query.parser import ParsedQuery, extract_anchor, normalize_text, tokenize
from hyperteg.query.task_types import (
    ATTRIBUTE_RETRIEVAL,
    COUNTING,
    EVIDENCE_SELECTION,
    REGION_READING,
    SPATIAL_RELATION,
)


# Fixed semantic relation ontology. It is independent of answer/evidence labels.
RELATION_TERMS = {
    "left": ("left of", "to the left", "left side", "left-hand side", "west of"),
    "right": ("right of", "to the right", "right side", "right-hand side", "east of"),
    "above": ("above", "over", "north of"),
    "below": ("below", "beneath", "underneath", "under", "south of"),
}


def infer_task_type_extended(question: str) -> str:
    q = normalize_text(question)
    if (
        q.startswith("how many")
        or q.startswith("count ")
        or q.startswith("give the number")
        or q.startswith("give the total number")
        or "total number of separate" in q
    ):
        return COUNTING

    evidence_cues = (
        "locate the text box",
        "where in the image",
        "select the visible occurrence",
        "point out the image region",
        "text box that displays",
        "can the inscription",
    )
    if any(cue in q for cue in evidence_cues):
        return EVIDENCE_SELECTION

    has_quoted_anchor = bool(re.search(r"['\"][^'\"]+['\"]", question))
    if has_quoted_anchor and extract_relation_extended(question) is not None:
        return SPATIAL_RELATION

    attribute_cues = (
        "longest",
        "shortest",
        "most characters",
        "fewest characters",
        "greatest number of characters",
        "smallest number of characters",
        "contains digits",
        "numerical digits",
        "numeric characters",
        "numerals",
        "largest image area",
        "greatest area",
        "spatial footprint",
        "bounding region",
    )
    if any(cue in q for cue in attribute_cues):
        return ATTRIBUTE_RETRIEVAL
    return REGION_READING


def extract_relation_extended(question: str) -> str | None:
    # Quoted text is an anchor or target literal, not part of the relation cue.
    masked = re.sub(r"'[^']*'|\"[^\"]*\"", " quoted_text ", question)
    q = normalize_text(masked)
    for relation, terms in RELATION_TERMS.items():
        if any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", q) for term in terms):
            return relation
    return None


def extract_attribute_extended(question: str) -> str | None:
    q = normalize_text(question)
    if "longest" in q or "most characters" in q or "greatest number of characters" in q:
        return "longest"
    if "shortest" in q or "fewest characters" in q or "smallest number of characters" in q:
        return "shortest"
    if any(term in q for term in ("digit", "numeric", "numeral")):
        return "digits"
    if any(term in q for term in ("area", "spatial footprint", "bounding region")):
        return "largest_area"
    return None


def parse_query_extended(question: str) -> ParsedQuery:
    task_type = infer_task_type_extended(question)
    relation = extract_relation_extended(question) if task_type == SPATIAL_RELATION else None
    return ParsedQuery(
        raw_question=question,
        task_type=task_type,
        anchor_text=extract_anchor(question, relation),
        relation=relation,
        attribute=extract_attribute_extended(question) if task_type == ATTRIBUTE_RETRIEVAL else None,
        # The benchmark asks for a count; incidental words such as "one or more"
        # describe text content and are not an expected evidence cardinality.
        expected_evidence_count=None,
        normalized_tokens=tokenize(question),
    )


def _semantic_features(question: str) -> Counter[str]:
    normalized = normalize_text(re.sub(r"['\"][^'\"]+['\"]", " quoted_text ", question))
    words = re.findall(r"[a-z0-9]+", normalized)
    features: Counter[str] = Counter()
    for word in words:
        features[f"w:{word}"] += 1
    for left, right in zip(words, words[1:]):
        features[f"b:{left}_{right}"] += 1
    compact = " ".join(words)
    for width in (3, 4, 5):
        for index in range(max(len(compact) - width + 1, 0)):
            features[f"c{width}:{compact[index:index + width]}"] += 1
    return features


def has_explicit_counting_intent(question: str) -> bool:
    """Detect cardinal questions without confusing text-length attributes."""
    normalized = " ".join(question.strip().lower().split())
    if re.search(r"\bhow many\b", normalized):
        return True
    if re.match(r"^(?:please\s+)?count\b", normalized):
        return True
    if re.match(r"^(?:give|provide|report|state)\b.*\b(?:total\s+number|number|count)\b", normalized):
        return True
    return bool(re.match(r"^what\s+is\s+the\s+(?:total\s+)?(?:number|count)\b", normalized))


class DevelopmentTrainedQueryParser:
    """Lightweight task parser fitted only on approved development paraphrases."""

    def __init__(self, examples: Iterable[tuple[str, str]]) -> None:
        rows = list(examples)
        if not rows:
            raise ValueError("development parser requires labeled development paraphrases")
        document_frequency: Counter[str] = Counter()
        raw_features: list[tuple[Counter[str], str]] = []
        for question, task in rows:
            features = _semantic_features(question)
            raw_features.append((features, task))
            document_frequency.update(features)
        count = len(raw_features)
        self.idf = {
            feature: math.log((1 + count) / (1 + frequency)) + 1.0
            for feature, frequency in document_frequency.items()
        }
        totals: dict[str, Counter[str]] = defaultdict(Counter)
        task_counts: Counter[str] = Counter()
        for features, task in raw_features:
            totals[task].update({feature: value * self.idf[feature] for feature, value in features.items()})
            task_counts[task] += 1
        self.centroids: dict[str, dict[str, float]] = {}
        for task, values in totals.items():
            averaged = {feature: value / task_counts[task] for feature, value in values.items()}
            norm = math.sqrt(sum(value * value for value in averaged.values())) or 1.0
            self.centroids[task] = {feature: value / norm for feature, value in averaged.items()}
        self.training_count = count
        self.task_counts = dict(task_counts)

    def infer_task_type(self, question: str) -> str:
        relation = extract_relation_extended(question)
        has_quoted_text = bool(re.search(r"['\"][^'\"]+['\"]", question))
        if has_quoted_text:
            return SPATIAL_RELATION if relation is not None else EVIDENCE_SELECTION

        features = _semantic_features(question)
        weighted = {
            feature: value * self.idf.get(feature, 0.0)
            for feature, value in features.items()
            if feature in self.idf
        }
        norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
        scores = {
            task: sum((value / norm) * centroid.get(feature, 0.0) for feature, value in weighted.items())
            for task, centroid in self.centroids.items()
            if task in {REGION_READING, ATTRIBUTE_RETRIEVAL, COUNTING}
        }
        return max(scores, key=scores.get) if scores else REGION_READING

    def parse(self, question: str) -> ParsedQuery:
        task_type = self.infer_task_type(question)
        relation = extract_relation_extended(question) if task_type == SPATIAL_RELATION else None
        return ParsedQuery(
            raw_question=question,
            task_type=task_type,
            anchor_text=extract_anchor(question, relation),
            relation=relation,
            attribute=extract_attribute_extended(question) if task_type == ATTRIBUTE_RETRIEVAL else None,
            expected_evidence_count=None,
            normalized_tokens=tokenize(question),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "training_count": self.training_count,
            "task_counts": self.task_counts,
            "feature_count": len(self.idf),
            "classifier": "TF-IDF word/character n-gram nearest centroid with quoted-query structural routing",
            "relation_ontology": {key: list(values) for key, values in RELATION_TERMS.items()},
        }


class CardinalityAwareDevelopmentParser(DevelopmentTrainedQueryParser):
    """Development-trained parser with an explicit cardinal-question guard."""

    def infer_task_type(self, question: str) -> str:
        has_quoted_text = bool(re.search(r"['\"][^'\"]+['\"]", question))
        if not has_quoted_text and has_explicit_counting_intent(question):
            return COUNTING
        if not has_quoted_text and extract_attribute_extended(question) is not None:
            return ATTRIBUTE_RETRIEVAL
        return super().infer_task_type(question)

    def to_dict(self) -> dict[str, object]:
        return {
            **super().to_dict(),
            "cardinality_guard": True,
        }


class FinalNaturalQueryParser(CardinalityAwareDevelopmentParser):
    """Frozen project parser for naturalized queries after the cardinality repair."""

    VERSION = "qaev-natural-query-parser-v1.0"

    def to_dict(self) -> dict[str, object]:
        return {
            **super().to_dict(),
            "parser_class": self.__class__.__name__,
            "version": self.VERSION,
            "status": "final",
        }
