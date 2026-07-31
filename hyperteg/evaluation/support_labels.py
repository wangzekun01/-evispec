from __future__ import annotations

from collections import Counter

from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode
from hyperteg.evaluation.metrics import exact_match, evidence_answer_consistency, evidence_scores, normalize_answer


SUPPORTED_CORRECT_ANSWER = "supported_correct_answer"
UNSUPPORTED_CORRECT_ANSWER = "unsupported_correct_answer"
HALLUCINATED_ANSWER = "hallucinated_answer"
WRONG_ANSWER_WITH_EVIDENCE = "wrong_answer_with_evidence"
NO_ANSWER_OR_NO_EVIDENCE = "no_answer_or_no_evidence"


def _prediction_nodes(prediction: EvidenceCandidate) -> list[TextNode]:
    nodes: list[TextNode] = []
    for item in prediction.metadata.get("evidence_nodes", []):
        if isinstance(item, TextNode):
            nodes.append(item)
        elif isinstance(item, dict):
            nodes.append(TextNode.from_dict(item))
    return nodes


def classify_support_label(sample: TextEvidenceSample, prediction: EvidenceCandidate, *, iou_threshold: float = 0.5) -> str:
    evidence = _prediction_nodes(prediction)
    if not normalize_answer(prediction.answer) or not evidence:
        return NO_ANSWER_OR_NO_EVIDENCE

    scores = evidence_scores(evidence, sample.evidence_nodes, iou_threshold=iou_threshold)
    answer_correct = exact_match(prediction.answer, sample.answer) == 1.0
    evidence_matched = scores["evidence_recall"] > 0.0
    answer_in_evidence = evidence_answer_consistency(prediction.answer, evidence) == 1.0

    if answer_correct and evidence_matched:
        return SUPPORTED_CORRECT_ANSWER
    if answer_correct:
        return UNSUPPORTED_CORRECT_ANSWER
    if evidence_matched:
        return WRONG_ANSWER_WITH_EVIDENCE
    if answer_in_evidence:
        return HALLUCINATED_ANSWER
    return HALLUCINATED_ANSWER


def support_label_counts(samples: list[TextEvidenceSample], predictions: list[EvidenceCandidate]) -> dict[str, int]:
    by_id = {prediction.sample_id: prediction for prediction in predictions}
    counts: Counter[str] = Counter()
    for sample in samples:
        prediction = by_id.get(
            sample.sample_id,
            EvidenceCandidate(
                candidate_id=f"{sample.sample_id}::missing",
                sample_id=sample.sample_id,
                answer="",
                evidence_node_ids=[],
                metadata={"evidence_nodes": []},
            ),
        )
        counts[classify_support_label(sample, prediction)] += 1
    return dict(counts)


def support_label_rates(samples: list[TextEvidenceSample], predictions: list[EvidenceCandidate]) -> dict[str, float]:
    counts = support_label_counts(samples, predictions)
    total = max(sum(counts.values()), 1)
    labels = [
        SUPPORTED_CORRECT_ANSWER,
        UNSUPPORTED_CORRECT_ANSWER,
        HALLUCINATED_ANSWER,
        WRONG_ANSWER_WITH_EVIDENCE,
        NO_ANSWER_OR_NO_EVIDENCE,
    ]
    return {label: counts.get(label, 0) / total for label in labels}
