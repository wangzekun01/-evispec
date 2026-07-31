from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any, Callable

from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode
from hyperteg.evaluation.metrics import exact_match, evidence_answer_consistency, evidence_scores, normalize_answer
from hyperteg.hypergraph.utils import bbox_iou, text_similarity


CORRECT_SUPPORTED = "correct_supported"
CORRECT_UNSUPPORTED = "correct_unsupported"
INCORRECT_EVIDENCE_RELATED = "incorrect_evidence_related"
INCORRECT_UNSUPPORTED = "incorrect_unsupported"
NO_ANSWER_OR_NO_EVIDENCE = "no_answer_or_no_evidence"

OCR_AVAILABLE = "available"
OCR_RECOGNITION_ERROR = "recognition_error"
OCR_LOCALIZATION_ERROR = "localization_error"
OCR_ABSENT = "absent"


def prediction_nodes(prediction: EvidenceCandidate) -> list[TextNode]:
    nodes: list[TextNode] = []
    for item in prediction.metadata.get("evidence_nodes", []):
        if isinstance(item, TextNode):
            nodes.append(item)
        elif isinstance(item, dict):
            nodes.append(TextNode.from_dict(item))
    return nodes


def offline_support_taxonomy(
    sample: TextEvidenceSample,
    prediction: EvidenceCandidate,
    *,
    iou_threshold: float = 0.5,
) -> str:
    """GT-dependent taxonomy for retrospective evaluation only."""
    selected = prediction_nodes(prediction)
    if not normalize_answer(prediction.answer) or not selected:
        return NO_ANSWER_OR_NO_EVIDENCE
    answer_correct = exact_match(prediction.answer, sample.answer) == 1.0
    evidence_recall = evidence_scores(selected, sample.evidence_nodes, iou_threshold=iou_threshold)["evidence_recall"]
    if answer_correct and evidence_recall > 0.0:
        return CORRECT_SUPPORTED
    if answer_correct:
        return CORRECT_UNSUPPORTED
    if evidence_recall > 0.0 or evidence_answer_consistency(prediction.answer, selected) > 0.0:
        return INCORRECT_EVIDENCE_RELATED
    return INCORRECT_UNSUPPORTED


def classify_gt_evidence_node_availability(
    gt_node: TextNode,
    candidate_nodes: list[TextNode],
    *,
    iou_threshold: float = 0.5,
    text_threshold: float = 0.8,
) -> str:
    """Assign one mutually exclusive OCR availability status to one GT evidence node."""
    if not candidate_nodes:
        return OCR_ABSENT
    pairs = [
        (bbox_iou(gt_node, candidate), text_similarity(gt_node.text, candidate.text))
        for candidate in candidate_nodes
    ]
    if any(iou >= iou_threshold and similarity >= text_threshold for iou, similarity in pairs):
        return OCR_AVAILABLE
    if any(iou >= iou_threshold for iou, _ in pairs):
        return OCR_RECOGNITION_ERROR
    if any(similarity >= text_threshold for _, similarity in pairs):
        return OCR_LOCALIZATION_ERROR
    return OCR_ABSENT


def ocr_availability_report(
    samples: list[TextEvidenceSample],
    candidates_by_sample: dict[str, list[TextNode]],
    *,
    iou_threshold: float = 0.5,
    text_threshold: float = 0.8,
) -> dict[str, Any]:
    node_counts: Counter[str] = Counter()
    sample_counts: Counter[str] = Counter()
    task_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for sample in samples:
        candidates = candidates_by_sample.get(sample.sample_id, [])
        statuses = [
            classify_gt_evidence_node_availability(
                node,
                candidates,
                iou_threshold=iou_threshold,
                text_threshold=text_threshold,
            )
            for node in sample.evidence_nodes
        ]
        node_counts.update(statuses)
        task_counts[sample.task_type].update(statuses)
        if statuses and all(status == OCR_AVAILABLE for status in statuses):
            sample_counts["all_evidence_available"] += 1
        elif any(status == OCR_AVAILABLE for status in statuses):
            sample_counts["partially_available"] += 1
        else:
            sample_counts["no_gt_evidence_available"] += 1
    node_total = max(sum(node_counts.values()), 1)
    sample_total = max(len(samples), 1)
    return {
        "sample_count": len(samples),
        "gt_evidence_node_count": sum(node_counts.values()),
        "node_counts": dict(node_counts),
        "node_rates": {key: value / node_total for key, value in sorted(node_counts.items())},
        "sample_counts": dict(sample_counts),
        "sample_rates": {key: value / sample_total for key, value in sorted(sample_counts.items())},
        "by_task_type_node_counts": {key: dict(value) for key, value in sorted(task_counts.items())},
        "definitions": {
            OCR_AVAILABLE: f"same candidate has IoU >= {iou_threshold} and text similarity >= {text_threshold}",
            OCR_RECOGNITION_ERROR: f"a candidate has IoU >= {iou_threshold}, but no overlapping candidate reaches text similarity {text_threshold}",
            OCR_LOCALIZATION_ERROR: f"a candidate reaches text similarity >= {text_threshold}, but none reaches IoU {iou_threshold}",
            OCR_ABSENT: "neither a sufficiently overlapping nor text-matching candidate exists",
        },
    }


def answer_ocr_alignment(
    sample: TextEvidenceSample,
    candidate_answer: str,
    candidate_nodes: list[TextNode],
    *,
    iou_threshold: float = 0.5,
    text_threshold: float = 0.8,
) -> str:
    statuses = [
        classify_gt_evidence_node_availability(
            node,
            candidate_nodes,
            iou_threshold=iou_threshold,
            text_threshold=text_threshold,
        )
        for node in sample.evidence_nodes
    ]
    available = bool(statuses) and all(status == OCR_AVAILABLE for status in statuses)
    correct = exact_match(candidate_answer, sample.answer) == 1.0
    return f"{'correct' if correct else 'incorrect'}_{'available' if available else 'unavailable'}"


def _binary_scores(labels: list[int], predictions: list[int]) -> dict[str, float]:
    tp = sum(label == 1 and pred == 1 for label, pred in zip(labels, predictions))
    fp = sum(label == 0 and pred == 1 for label, pred in zip(labels, predictions))
    fn = sum(label == 1 and pred == 0 for label, pred in zip(labels, predictions))
    tn = sum(label == 0 and pred == 0 for label, pred in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": 0.5 * (recall + specificity),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def select_support_threshold(
    validation_rows: list[dict[str, Any]],
    *,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Select a deployment threshold using validation rows only."""
    grid = thresholds or [round(value / 20.0, 2) for value in range(4, 20)]
    labels = [
        int(float(row.get("answer_accuracy", 0.0)) == 1.0 and float(row.get("evidence_recall", 0.0)) > 0.0)
        for row in validation_rows
    ]
    sweep: list[dict[str, Any]] = []
    for threshold in grid:
        predicted = [int(float(row.get("verification_score", 0.0)) >= threshold) for row in validation_rows]
        metrics = _binary_scores(labels, predicted)
        sweep.append({"threshold": threshold, **metrics})
    selected = max(
        sweep,
        key=lambda row: (float(row["f1"]), float(row["balanced_accuracy"]), float(row["precision"]), float(row["threshold"])),
        default={"threshold": 0.5, "f1": 0.0, "balanced_accuracy": 0.0},
    )
    return {
        "selected_threshold": float(selected["threshold"]),
        "selection_rule": "maximize validation F1; tie-break by balanced accuracy, precision, then higher threshold",
        "positive_definition": "answer_exact_match AND selected_evidence_recall_gt_0",
        "validation_count": len(validation_rows),
        "selected_metrics": selected,
        "sweep": sweep,
    }


def risk_coverage_curve(rows: list[dict[str, Any]]) -> list[dict[str, float]]:
    ordered = sorted(rows, key=lambda row: float(row.get("verification_score", 0.0)), reverse=True)
    if not ordered:
        return []
    points: list[dict[str, float]] = []
    total = len(ordered)
    for accepted in range(1, total + 1):
        subset = ordered[:accepted]
        accuracy = sum(float(row.get("answer_accuracy", 0.0)) for row in subset) / accepted
        unsupported = sum(float(row.get("evidence_recall", 0.0)) == 0.0 for row in subset) / accepted
        points.append(
            {
                "coverage": accepted / total,
                "risk": 1.0 - accuracy,
                "accepted_accuracy": accuracy,
                "zero_evidence_recall_among_accepted": unsupported,
                "threshold": float(subset[-1].get("verification_score", 0.0)),
            }
        )
    return points


def clustered_paired_bootstrap(
    rows: list[dict[str, Any]],
    baseline_key: str,
    comparison_key: str,
    *,
    value_fn: Callable[[dict[str, Any], str], float],
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 20260721,
) -> dict[str, float | int]:
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[str(row.get("image_id", row.get("sample_id", "")))].append(row)
    image_ids = sorted(by_image)
    if not image_ids:
        return {"mean_delta": 0.0, "lower": 0.0, "upper": 0.0, "iterations": iterations, "cluster_count": 0}

    def mean_for(sampled_images: list[str], key: str) -> float:
        values = [value_fn(row, key) for image_id in sampled_images for row in by_image[image_id]]
        return sum(values) / len(values) if values else 0.0

    baseline = mean_for(image_ids, baseline_key)
    comparison = mean_for(image_ids, comparison_key)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        sampled = [image_ids[rng.randrange(len(image_ids))] for _ in image_ids]
        deltas.append(mean_for(sampled, comparison_key) - mean_for(sampled, baseline_key))
    ordered = sorted(deltas)
    alpha = (1.0 - confidence) / 2.0
    lower_index = min(max(round((len(ordered) - 1) * alpha), 0), len(ordered) - 1)
    upper_index = min(max(round((len(ordered) - 1) * (1.0 - alpha)), 0), len(ordered) - 1)
    return {
        "baseline_mean": baseline,
        "comparison_mean": comparison,
        "mean_delta": comparison - baseline,
        "lower": ordered[lower_index],
        "upper": ordered[upper_index],
        "iterations": iterations,
        "confidence": confidence,
        "cluster_count": len(image_ids),
    }
