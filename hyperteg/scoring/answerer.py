from __future__ import annotations

from hyperteg.data.schema import TextNode
from hyperteg.query.parser import ParsedQuery


def answer_from_evidence(selected_nodes: list[TextNode], query: ParsedQuery, fallback_answer: str = "") -> str:
    if fallback_answer:
        return fallback_answer
    if query.task_type == "counting":
        return str(len(selected_nodes))
    texts = [node.text for node in selected_nodes if node.text]
    return " ".join(texts).strip()
