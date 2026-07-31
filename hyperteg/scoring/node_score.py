from __future__ import annotations

from hyperteg.data.schema import TextNode
from hyperteg.hypergraph.utils import node_matches_text, normalize_text, text_similarity
from hyperteg.query.parser import ParsedQuery


def answer_relevance(candidate_answer: str | None, node: TextNode) -> float:
    if not candidate_answer:
        return 0.0
    return text_similarity(candidate_answer, node.text)


def node_score(
    node: TextNode,
    query: ParsedQuery,
    *,
    candidate_answer: str | None = None,
    weights: dict | None = None,
) -> float:
    weights = weights or {}
    text = normalize_text(node.text)
    if not text:
        return 0.0
    tokens = set(text.split())
    query_tokens = set(query.normalized_tokens)
    overlap = len(tokens & query_tokens) / len(query_tokens) if query_tokens else 0.0
    anchor_boost = 0.4 if node_matches_text(node, query.anchor_text) else 0.0
    attribute_boost = 0.2 if query.attribute and query.attribute in text else 0.0
    token_similarity = max([text_similarity(node.text, token) for token in query_tokens] or [0.0])
    confidence = float(node.confidence) if node.confidence is not None else 0.5
    answer_weight = float(weights.get("lambda_a_node", 0.6))
    answer_boost = answer_weight * answer_relevance(candidate_answer, node)
    return min(2.0, 0.35 * overlap + 0.25 * token_similarity + 0.2 * confidence + anchor_boost + attribute_boost + answer_boost)
