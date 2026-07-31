from __future__ import annotations

import string
from collections import defaultdict
from typing import Iterable

from hyperteg.data.schema import EvidenceCandidate, TextEvidenceSample, TextNode


def normalize_answer(text: str) -> str:
    cleaned = " ".join(str(text).strip().lower().split())
    return cleaned.strip(string.punctuation + " ")


def levenshtein_distance(a: str, b: str) -> int:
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


def normalized_levenshtein_similarity(prediction: str, target: str) -> float:
    pred_norm = normalize_answer(prediction)
    target_norm = normalize_answer(target)
    denom = max(len(pred_norm), len(target_norm), 1)
    return max(0.0, 1.0 - levenshtein_distance(pred_norm, target_norm) / denom)


def exact_match(prediction: str, target: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(target))


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def evidence_matches(
    predicted: Iterable[TextNode],
    target: Iterable[TextNode],
    iou_threshold: float = 0.5,
) -> tuple[int, list[float], list[tuple[TextNode, TextNode]]]:
    pred_items = list(predicted)
    target_items = list(target)
    matched_targets: set[int] = set()
    matched_pairs: list[tuple[TextNode, TextNode]] = []
    iou_values: list[float] = []
    for pred in pred_items:
        best_iou = 0.0
        best_index = None
        for index, tgt in enumerate(target_items):
            if index in matched_targets:
                continue
            iou = bbox_iou(pred.bbox, tgt.bbox)
            if iou > best_iou:
                best_iou = iou
                best_index = index
        if best_index is not None and best_iou >= iou_threshold:
            matched_targets.add(best_index)
            matched_pairs.append((pred, target_items[best_index]))
            iou_values.append(best_iou)
    return len(matched_pairs), iou_values, matched_pairs


def evidence_scores(predicted: Iterable[TextNode], target: Iterable[TextNode], iou_threshold: float = 0.5) -> dict[str, float]:
    pred_items = list(predicted)
    target_items = list(target)
    matches, iou_values, matched_pairs = evidence_matches(pred_items, target_items, iou_threshold=iou_threshold)
    precision = matches / len(pred_items) if pred_items else 0.0
    recall = matches / len(target_items) if target_items else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    text_acc = (
        sum(exact_match(pred.text, tgt.text) for pred, tgt in matched_pairs) / len(matched_pairs)
        if matched_pairs
        else 0.0
    )
    return {
        "evidence_precision": precision,
        "evidence_recall": recall,
        "evidence_f1": f1,
        "evidence_iou": sum(iou_values) / len(iou_values) if iou_values else 0.0,
        "evidence_text_accuracy": text_acc,
    }


def unsupported_answer(predicted_answer: str, target_answer: str, predicted_evidence: Iterable[TextNode], target_evidence: Iterable[TextNode]) -> bool:
    if not exact_match(predicted_answer, target_answer):
        return False
    return evidence_scores(predicted_evidence, target_evidence)["evidence_recall"] == 0.0


def zero_evidence_recall(predicted_answer: str, predicted_evidence: Iterable[TextNode], target_evidence: Iterable[TextNode]) -> bool:
    if not normalize_answer(predicted_answer):
        return False
    return evidence_scores(predicted_evidence, target_evidence)["evidence_recall"] == 0.0


def hallucinated_answer(predicted_answer: str, predicted_evidence: Iterable[TextNode], target_evidence: Iterable[TextNode]) -> bool:
    """Backward-compatible alias for historical outputs.

    The quantity is not a semantic hallucination judgment. New protocols should
    report it as zero-evidence-recall rate (ZERR).
    """
    return zero_evidence_recall(predicted_answer, predicted_evidence, target_evidence)


def evidence_answer_consistency(predicted_answer: str, predicted_evidence: Iterable[TextNode]) -> float:
    answer = normalize_answer(predicted_answer)
    if not answer:
        return 0.0
    evidence_text = " ".join(normalize_answer(item.text) for item in predicted_evidence)
    return float(answer in evidence_text)


def _prediction_nodes(prediction: EvidenceCandidate) -> list[TextNode]:
    payload = prediction.metadata.get("evidence_nodes", [])
    nodes: list[TextNode] = []
    for item in payload:
        if isinstance(item, TextNode):
            nodes.append(item)
        elif isinstance(item, dict):
            nodes.append(TextNode.from_dict(item))
    return nodes


def _empty_prediction(sample_id: str) -> EvidenceCandidate:
    return EvidenceCandidate(
        candidate_id=f"{sample_id}::missing",
        sample_id=sample_id,
        answer="",
        evidence_node_ids=[],
        metadata={"missing": True, "evidence_nodes": []},
    )


def row_metrics(sample: TextEvidenceSample, prediction: EvidenceCandidate) -> dict[str, float]:
    predicted_evidence = _prediction_nodes(prediction)
    ev_scores = evidence_scores(predicted_evidence, sample.evidence_nodes)
    eac = evidence_answer_consistency(prediction.answer, predicted_evidence)
    answer_acc = exact_match(prediction.answer, sample.answer)
    strict_success = float(answer_acc == 1.0 and ev_scores["evidence_f1"] == 1.0 and eac == 1.0)
    return {
        "answer_accuracy": answer_acc,
        "anls": normalized_levenshtein_similarity(prediction.answer, sample.answer),
        "evidence_precision": ev_scores["evidence_precision"],
        "evidence_recall": ev_scores["evidence_recall"],
        "evidence_f1": ev_scores["evidence_f1"],
        "evidence_iou": ev_scores["evidence_iou"],
        "evidence_text_accuracy": ev_scores["evidence_text_accuracy"],
        "unsupported_answer_rate": float(unsupported_answer(prediction.answer, sample.answer, predicted_evidence, sample.evidence_nodes)),
        "zero_evidence_recall_rate": float(zero_evidence_recall(prediction.answer, predicted_evidence, sample.evidence_nodes)),
        "hallucinated_answer_rate": float(hallucinated_answer(prediction.answer, predicted_evidence, sample.evidence_nodes)),
        "evidence_answer_consistency": eac,
        "strict_success": strict_success,
    }


def aggregate_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {
            "count": 0,
            "answer_accuracy": 0.0,
            "anls": 0.0,
            "evidence_precision": 0.0,
            "evidence_recall": 0.0,
            "evidence_f1": 0.0,
            "evidence_iou": 0.0,
            "evidence_text_accuracy": 0.0,
            "unsupported_answer_rate": 0.0,
            "zero_evidence_recall_rate": 0.0,
            "hallucinated_answer_rate": 0.0,
            "evidence_answer_consistency": 0.0,
            "strict_success": 0.0,
        }
    keys = [key for key in rows[0].keys() if key != "count"]
    output = {"count": len(rows)}
    output.update({key: sum(row[key] for row in rows) / len(rows) for key in keys})
    return output


def compute_metric_report(samples: list[TextEvidenceSample], predictions: list[EvidenceCandidate]) -> dict[str, object]:
    by_prediction_id = {prediction.sample_id: prediction for prediction in predictions}
    overall_rows: list[dict[str, float]] = []
    by_task: dict[str, list[dict[str, float]]] = defaultdict(list)
    by_tag: dict[str, list[dict[str, float]]] = defaultdict(list)
    for sample in samples:
        prediction = by_prediction_id.get(sample.sample_id, _empty_prediction(sample.sample_id))
        row = row_metrics(sample, prediction)
        overall_rows.append(row)
        by_task[sample.task_type].append(row)
        for tag in sample.difficulty_tags:
            by_tag[tag].append(row)
    return {
        "overall": aggregate_rows(overall_rows),
        "by_task_type": {key: aggregate_rows(value) for key, value in sorted(by_task.items())},
        "by_difficulty_tag": {key: aggregate_rows(value) for key, value in sorted(by_tag.items())},
    }


def compare_metric_reports(recomputed: dict[str, object], old: dict[str, object]) -> dict[str, dict[str, float]]:
    diff: dict[str, dict[str, float]] = {}
    for section in ["overall"]:
        left = recomputed.get(section, {})
        right = old.get(section, {})
        if not isinstance(left, dict) or not isinstance(right, dict):
            continue
        section_diff: dict[str, float] = {}
        for key, value in left.items():
            if key not in right or key == "count":
                continue
            try:
                section_diff[key] = abs(float(value) - float(right[key]))
            except (TypeError, ValueError):
                continue
        diff[section] = section_diff
    return diff
