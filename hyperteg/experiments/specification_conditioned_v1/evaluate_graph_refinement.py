"""Validation-selected graph refinements over the minimal specification policy.

The experiment is deliberately isolated from the manuscript runtime.  It uses
only saved OCR candidates and fixed VLM answers.  The image-disjoint validation
split selects three deterministic refinements:

* unary attribute-constraint edges for extrema and digit predicates;
* predicate-conditioned set-membership edges for counting questions; and
* a relation-edge score that can use proximity and anchor compatibility.

Benchmark task labels are retained only for reporting strata.  Every inference
decision is made from the question-derived verification specification.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any, Iterable

from hyperteg.data.image_split import make_image_disjoint_split
from hyperteg.data.loaders import load_text_evidence_samples
from hyperteg.data.schema import Hyperedge, TextEvidenceSample, TextNode
from hyperteg.evaluation.metrics import aggregate_rows, evidence_scores, row_metrics
from hyperteg.hypergraph.attribute_edges import attribute_candidates
from hyperteg.hypergraph.relation_edges import build_relation_hyperedges
from hyperteg.hypergraph.utils import node_matches_text, normalize_text, text_similarity
from hyperteg.scoring.selector import lexical_answer_select, package_selection, top_confidence_select

from .asset_adapters import ADAPTER_CHOICES, adapt_candidate_index, adapt_samples
from .evaluate_naturalized_evidence import _held_out_rewrites
from .runtime import (
    CALIBRATION_SOURCES,
    FIXED_VLM_SOURCES,
    asset_paths,
    candidate_index,
    frozen_selection_weights,
    load_config,
    load_proposals,
    prediction_from_selection,
    proposal_paths,
)
from .specification import VerificationSpecification, derive_specification


MINIMAL_SPECIFICATION = "minimal_specification"
ATTRIBUTE_GRAPH = "attribute_constraint_graph"
SET_GRAPH = "predicate_set_graph"
RELATION_GRAPH = "refined_relation_graph"
FULL_GRAPH_REFINED = "graph_refined_specification"

METHODS = (
    MINIMAL_SPECIFICATION,
    ATTRIBUTE_GRAPH,
    SET_GRAPH,
    RELATION_GRAPH,
    FULL_GRAPH_REFINED,
)

_QUOTED_LITERAL = re.compile(r"['\"]([^'\"]+)['\"]")


def extract_query_literal(question: str) -> str | None:
    for match in _QUOTED_LITERAL.finditer(question):
        value = " ".join(match.group(1).split())
        if value:
            return value
    return None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _confidence(node: TextNode) -> float:
    return float(node.confidence) if node.confidence is not None else 0.0


def _selection(
    nodes: list[TextNode],
    query,
    hyperedges: list[Hyperedge],
    selected_nodes: list[TextNode],
    *,
    answer: str,
    weights: dict[str, float],
    gamma_h: float,
    operation: str,
    **metadata: Any,
) -> dict[str, Any]:
    result = package_selection(
        nodes,
        query,
        hyperedges,
        selected_nodes=selected_nodes,
        weights=weights,
        gamma_h=gamma_h,
        candidate_answer=answer,
    )
    result["metadata"] = {"specification_operation": operation, **metadata}
    return result


def _relation_edges(
    nodes: list[TextNode], specification: VerificationSpecification, question: str, thresholds: dict[str, Any]
) -> list[Hyperedge]:
    return build_relation_hyperedges(nodes, specification.to_query(question), thresholds)


def _minimal_relation_selection(
    nodes: list[TextNode],
    question: str,
    answer: str,
    specification: VerificationSpecification,
    edges: list[Hyperedge],
    *,
    weights: dict[str, float],
    gamma_h: float,
) -> dict[str, Any]:
    by_id = {node.node_id: node for node in nodes}
    ranked: dict[str, tuple[TextNode, float]] = {}
    for edge in edges:
        if edge.edge_type != "relation" or edge.metadata.get("relation_type") != specification.relation:
            continue
        anchor = by_id.get(str(edge.metadata.get("anchor_node_id", "")))
        target = by_id.get(str(edge.metadata.get("target_node_id", "")))
        if anchor is None or target is None:
            continue
        if specification.anchor and not node_matches_text(anchor, specification.anchor):
            continue
        score = (
            float(edge.metadata.get("reliability", edge.weight))
            + text_similarity(answer, target.text)
            + 0.1 * _confidence(target)
        )
        current = ranked.get(target.node_id)
        if current is None or score > current[1]:
            ranked[target.node_id] = (target, score)
    selected = [max(ranked.values(), key=lambda item: item[1])[0]] if ranked else lexical_answer_select(
        nodes, answer, k=1
    )
    return _selection(
        nodes,
        specification.to_query(question),
        edges,
        selected,
        answer=answer,
        weights=weights,
        gamma_h=gamma_h,
        operation="minimal_relation_graph",
    )


def _minimal_selection(
    nodes: list[TextNode],
    question: str,
    answer: str,
    specification: VerificationSpecification,
    *,
    thresholds: dict[str, Any],
    weights: dict[str, float],
    gamma_h: float,
    relation_edges: list[Hyperedge] | None = None,
) -> dict[str, Any]:
    query = specification.to_query(question)
    if specification.relation_required:
        edges = relation_edges if relation_edges is not None else _relation_edges(nodes, specification, question, thresholds)
        result = _minimal_relation_selection(
            nodes,
            question,
            answer,
            specification,
            edges,
            weights=weights,
            gamma_h=gamma_h,
        )
        return result
    if specification.set_required:
        return _selection(
            nodes,
            query,
            [],
            top_confidence_select(nodes, k=specification.maximum_cardinality),
            answer=answer,
            weights=weights,
            gamma_h=gamma_h,
            operation="minimal_confidence_bounded_set",
        )
    if specification.group_required:
        literal = extract_query_literal(question)
        selected = lexical_answer_select(nodes, literal, k=1) if literal else lexical_answer_select(nodes, answer, k=1)
        return _selection(
            nodes,
            query,
            [],
            selected,
            answer=answer,
            weights=weights,
            gamma_h=gamma_h,
            operation="minimal_question_literal",
            literal_extracted=literal is not None,
        )
    return _selection(
        nodes,
        query,
        [],
        lexical_answer_select(nodes, answer, k=1),
        answer=answer,
        weights=weights,
        gamma_h=gamma_h,
        operation="minimal_answer_lexical",
    )


def _attribute_graph_selection(
    nodes: list[TextNode],
    question: str,
    answer: str,
    specification: VerificationSpecification,
    *,
    weights: dict[str, float],
    gamma_h: float,
) -> dict[str, Any] | None:
    candidates = attribute_candidates(nodes, specification.attribute)
    if not candidates:
        return None
    selected = lexical_answer_select(candidates, answer, k=1)
    edges = [
        Hyperedge(
            edge_id=f"attribute:{specification.attribute}:{node.node_id}",
            node_ids=[node.node_id],
            edge_type="attribute_constraint",
            weight=1.0,
            metadata={"attribute": specification.attribute, "reliability": 1.0},
        )
        for node in candidates
    ]
    return _selection(
        nodes,
        specification.to_query(question),
        edges,
        selected,
        answer=answer,
        weights=weights,
        gamma_h=gamma_h,
        operation="attribute_constraint_edge",
        attribute=specification.attribute,
        admissible_node_count=len(candidates),
    )


def _set_graph_selection(
    nodes: list[TextNode],
    question: str,
    answer: str,
    specification: VerificationSpecification,
    *,
    weights: dict[str, float],
    gamma_h: float,
    empty_fallback: str,
) -> dict[str, Any] | None:
    if specification.attribute != "digits":
        return None
    members = attribute_candidates(nodes, "digits")
    used_fallback = not members
    if not members and empty_fallback == "all_nodes":
        members = [node for node in nodes if normalize_text(node.text)]
    selected = sorted(members, key=_confidence, reverse=True)[: max(specification.maximum_cardinality, 1)]
    edges = []
    if members:
        edges.append(
            Hyperedge(
                edge_id="set:digits",
                node_ids=[node.node_id for node in members],
                edge_type="predicate_set",
                weight=1.0,
                metadata={"predicate": "contains_digits", "reliability": 1.0},
            )
        )
    return _selection(
        nodes,
        specification.to_query(question),
        edges,
        selected,
        answer=answer,
        weights=weights,
        gamma_h=gamma_h,
        operation="predicate_conditioned_set_edge",
        predicate="contains_digits",
        admissible_node_count=len(members),
        empty_predicate_fallback=used_fallback,
    )


def _relation_feature_rows(
    nodes: list[TextNode],
    edges: list[Hyperedge],
    specification: VerificationSpecification,
    answer: str,
) -> list[tuple[TextNode, tuple[float, float, float, float, float], Hyperedge]]:
    by_id = {node.node_id: node for node in nodes}
    usable: list[tuple[TextNode, TextNode, Hyperedge, float]] = []
    for edge in edges:
        if edge.edge_type != "relation" or edge.metadata.get("relation_type") != specification.relation:
            continue
        anchor = by_id.get(str(edge.metadata.get("anchor_node_id", "")))
        target = by_id.get(str(edge.metadata.get("target_node_id", "")))
        if anchor is None or target is None:
            continue
        usable.append((anchor, target, edge, float(edge.metadata.get("distance", 0.0))))
    max_distance = max((item[3] for item in usable), default=1.0) or 1.0
    rows = []
    for anchor, target, edge, distance in usable:
        rows.append(
            (
                target,
                (
                    text_similarity(answer, target.text),
                    _confidence(target),
                    float(edge.metadata.get("reliability", edge.weight)),
                    max(0.0, 1.0 - distance / max_distance),
                    text_similarity(specification.anchor or "", anchor.text),
                ),
                edge,
            )
        )
    return rows


def _refined_relation_selection(
    nodes: list[TextNode],
    question: str,
    answer: str,
    specification: VerificationSpecification,
    edges: list[Hyperedge],
    *,
    relation_weights: tuple[float, float, float, float, float],
    weights: dict[str, float],
    gamma_h: float,
) -> dict[str, Any]:
    feature_rows = _relation_feature_rows(nodes, edges, specification, answer)
    if not feature_rows:
        selected = lexical_answer_select(nodes, answer, k=1)
        operation = "refined_relation_lexical_fallback"
    else:
        best_by_target: dict[str, tuple[TextNode, float]] = {}
        for target, features, _ in feature_rows:
            score = sum(weight * value for weight, value in zip(relation_weights, features))
            current = best_by_target.get(target.node_id)
            if current is None or score > current[1]:
                best_by_target[target.node_id] = (target, score)
        selected = [max(best_by_target.values(), key=lambda item: item[1])[0]] if best_by_target else []
        operation = "validation_selected_relation_edge_score"
    return _selection(
        nodes,
        specification.to_query(question),
        edges,
        selected,
        answer=answer,
        weights=weights,
        gamma_h=gamma_h,
        operation=operation,
        relation_feature_weights=list(relation_weights),
    )


def _metric_record(sample: TextEvidenceSample, answer: str, selection: dict[str, Any], method: str) -> dict[str, Any]:
    prediction = prediction_from_selection(sample.sample_id, answer, selection, method=method)
    metrics = row_metrics(sample, prediction)
    return {
        "selected_node_ids": list(selection.get("node_ids", [])),
        "selected_count": len(selection.get("node_ids", [])),
        "evidence_precision": metrics["evidence_precision"],
        "evidence_recall": metrics["evidence_recall"],
        "evidence_f1": metrics["evidence_f1"],
        "zerr": metrics["zero_evidence_recall_rate"],
        "operation": selection.get("metadata", {}).get("specification_operation", ""),
    }


def _selection_f1(sample: TextEvidenceSample, selected: list[TextNode]) -> float:
    return float(evidence_scores(selected, sample.evidence_nodes)["evidence_f1"])


def _calibrate(
    project_root: Path, asset_root: Path, sample_id_adapter: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    attribute_rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
    set_rows: dict[str, list[tuple[float, float, float, float, float, float]]] = defaultdict(list)
    relation_rows: list[dict[str, Any]] = []
    audit: dict[str, Any] = {}

    for dataset, paths in asset_paths(asset_root).items():
        samples = adapt_samples(load_text_evidence_samples(paths["benchmark"]), sample_id_adapter)
        split = make_image_disjoint_split(samples, validation_fraction=0.2, seed=20260721)
        validation_ids = set(split.validation_sample_ids)
        candidates = adapt_candidate_index(
            candidate_index(paths["candidates"]), dataset, sample_id_adapter
        )
        proposals = load_proposals(
            {source: path for source, path in proposal_paths(project_root, asset_root, dataset).items() if source in CALIBRATION_SOURCES}
        )
        thresholds = load_config(project_root / "configs" / f"hyperteg_{dataset}_noise.yaml").get("thresholds", {})
        k_max = int(thresholds.get("K", 20))
        dataset_counts = defaultdict(int)

        for sample in samples:
            if sample.sample_id not in validation_ids:
                continue
            nodes = candidates.get(sample.sample_id, [])
            specification = derive_specification(sample.question, k_max=k_max)
            edges = (
                _relation_edges(nodes, specification, sample.question, thresholds)
                if specification.relation_required
                else []
            )
            for source in CALIBRATION_SOURCES:
                answer = proposals[source][sample.sample_id].answer_text
                minimal_nodes: list[TextNode]
                if specification.relation_required:
                    current = _minimal_relation_selection(
                        nodes,
                        sample.question,
                        answer,
                        specification,
                        edges,
                        weights={},
                        gamma_h=1.0,
                    )
                    minimal_nodes = list(current.get("nodes", []))
                    features = _relation_feature_rows(nodes, edges, specification, answer)
                    relation_rows.append(
                        {
                            "dataset": dataset,
                            "source": source,
                            "image_id": sample.image_id,
                            "fallback_f1": _selection_f1(sample, lexical_answer_select(nodes, answer, k=1)),
                            "candidates": [
                                {"features": values, "f1": _selection_f1(sample, [target])}
                                for target, values, _ in features
                            ],
                        }
                    )
                    dataset_counts["relation_rows"] += 1
                elif specification.set_required:
                    minimal_nodes = top_confidence_select(nodes, k=specification.maximum_cardinality)
                    if specification.attribute == "digits":
                        strict = attribute_candidates(nodes, "digits")
                        strict = sorted(strict, key=_confidence, reverse=True)[: max(specification.maximum_cardinality, 1)]
                        fallback = strict or top_confidence_select(nodes, k=specification.maximum_cardinality)
                        base_metrics = evidence_scores(minimal_nodes, sample.evidence_nodes)
                        strict_metrics = evidence_scores(strict, sample.evidence_nodes)
                        fallback_metrics = evidence_scores(fallback, sample.evidence_nodes)
                        set_rows["digits"].append(
                            (
                                float(base_metrics["evidence_f1"]),
                                float(base_metrics["evidence_recall"] == 0.0),
                                float(strict_metrics["evidence_f1"]),
                                float(strict_metrics["evidence_recall"] == 0.0),
                                float(fallback_metrics["evidence_f1"]),
                                float(fallback_metrics["evidence_recall"] == 0.0),
                            )
                        )
                        dataset_counts["set_digits_rows"] += 1
                else:
                    minimal_nodes = lexical_answer_select(nodes, answer, k=1)
                    if specification.attribute and not specification.group_required:
                        property_nodes = attribute_candidates(nodes, specification.attribute)
                        refined_nodes = lexical_answer_select(property_nodes, answer, k=1) if property_nodes else minimal_nodes
                        attribute_rows[specification.attribute].append(
                            (_selection_f1(sample, minimal_nodes), _selection_f1(sample, refined_nodes))
                        )
                        dataset_counts[f"attribute_{specification.attribute}_rows"] += 1
        audit[dataset] = {
            "validation_samples": len(validation_ids),
            "calibration_sources": list(CALIBRATION_SOURCES),
            **dict(dataset_counts),
        }

    relation_grid = [
        tuple(float(value) for value in values)
        for values in product(
            (0.25, 0.5, 1.0, 2.0),
            (0.0, 0.05, 0.1, 0.25),
            (0.25, 0.5, 1.0, 2.0),
            (0.0, 0.1, 0.25, 0.5, 1.0),
            (0.0, 0.1, 0.25, 0.5, 1.0),
        )
    ]
    relation_grid.append((1.0, 0.1, 1.0, 0.0, 0.0))

    relation_scores: list[dict[str, Any]] = []
    for candidate_weights in relation_grid:
        values = []
        for row in relation_rows:
            candidates = row["candidates"]
            if candidates:
                best = max(
                    candidates,
                    key=lambda item: sum(
                        weight * feature for weight, feature in zip(candidate_weights, item["features"])
                    ),
                )
                values.append(float(best["f1"]))
            else:
                values.append(float(row["fallback_f1"]))
        relation_scores.append(
            {"weights": list(candidate_weights), "mean_f1": sum(values) / len(values) if values else 0.0}
        )
    relation_scores.sort(
        key=lambda item: (
            -float(item["mean_f1"]),
            sum(float(value) != 0.0 for value in item["weights"]),
            sum(float(value) for value in item["weights"]),
            tuple(float(value) for value in item["weights"]),
        )
    )
    selected_relation = relation_scores[0] if relation_scores else {
        "weights": [1.0, 0.1, 1.0, 0.0, 0.0], "mean_f1": 0.0
    }

    attribute_policy: dict[str, Any] = {}
    enabled_attributes = []
    for attribute, rows in sorted(attribute_rows.items()):
        baseline = sum(row[0] for row in rows) / len(rows)
        refined = sum(row[1] for row in rows) / len(rows)
        enabled = refined > baseline
        if enabled:
            enabled_attributes.append(attribute)
        attribute_policy[attribute] = {
            "rows": len(rows), "minimal_f1": baseline, "constraint_graph_f1": refined, "enabled": enabled
        }

    set_policy: dict[str, Any] = {}
    enabled_sets = []
    empty_fallback = "all_nodes"
    for predicate, rows in sorted(set_rows.items()):
        means = [sum(row[index] for row in rows) / len(rows) for index in range(6)]
        variants = {
            "minimal": {"f1": means[0], "zerr": means[1]},
            "strict": {"f1": means[2], "zerr": means[3]},
            "all_nodes": {"f1": means[4], "zerr": means[5]},
        }
        selected_name = max(
            ("strict", "all_nodes"),
            key=lambda name: (variants[name]["f1"], -variants[name]["zerr"], name == "all_nodes"),
        )
        enabled = variants[selected_name]["f1"] > variants["minimal"]["f1"]
        if enabled:
            enabled_sets.append(predicate)
        if predicate == "digits":
            empty_fallback = selected_name
        set_policy[predicate] = {
            "rows": len(rows), "variants": variants, "selected": selected_name, "enabled": enabled
        }

    policy = {
        "relation_feature_order": ["answer_similarity", "ocr_confidence", "direction_reliability", "proximity", "anchor_similarity"],
        "relation_weights": selected_relation["weights"],
        "enabled_attribute_constraints": enabled_attributes,
        "enabled_set_predicates": enabled_sets,
        "empty_set_fallback": empty_fallback,
        "selection_data": "image-disjoint validation only",
        "calibration_sources": list(CALIBRATION_SOURCES),
    }
    report = {
        "policy": policy,
        "attribute_selection": attribute_policy,
        "set_selection": set_policy,
        "relation_baseline": next(
            (item for item in relation_scores if item["weights"] == [1.0, 0.1, 1.0, 0.0, 0.0]), None
        ),
        "relation_selected": selected_relation,
        "relation_top20": relation_scores[:20],
        "audit": audit,
        "stored_task_label_used_for_policy_selection": False,
    }
    return policy, report


def _evaluate_one(
    sample: TextEvidenceSample,
    nodes: list[TextNode],
    answer: str,
    *,
    thresholds: dict[str, Any],
    weights: dict[str, float],
    gamma_h: float,
    policy: dict[str, Any],
) -> tuple[VerificationSpecification, dict[str, dict[str, Any]]]:
    k_max = int(thresholds.get("K", 20))
    specification = derive_specification(sample.question, k_max=k_max)
    edges = (
        _relation_edges(nodes, specification, sample.question, thresholds)
        if specification.relation_required
        else []
    )
    minimal = _minimal_selection(
        nodes,
        sample.question,
        answer,
        specification,
        thresholds=thresholds,
        weights=weights,
        gamma_h=gamma_h,
        relation_edges=edges,
    )

    attribute = minimal
    if (
        not specification.relation_required
        and not specification.set_required
        and not specification.group_required
        and specification.attribute in set(policy["enabled_attribute_constraints"])
    ):
        attribute = _attribute_graph_selection(
            nodes,
            sample.question,
            answer,
            specification,
            weights=weights,
            gamma_h=gamma_h,
        ) or minimal

    set_graph = minimal
    if specification.set_required and specification.attribute in set(policy["enabled_set_predicates"]):
        set_graph = _set_graph_selection(
            nodes,
            sample.question,
            answer,
            specification,
            weights=weights,
            gamma_h=gamma_h,
            empty_fallback=str(policy["empty_set_fallback"]),
        ) or minimal

    relation = minimal
    if specification.relation_required:
        relation = _refined_relation_selection(
            nodes,
            sample.question,
            answer,
            specification,
            edges,
            relation_weights=tuple(float(value) for value in policy["relation_weights"]),
            weights=weights,
            gamma_h=gamma_h,
        )

    if specification.relation_required:
        full = relation
    elif specification.set_required:
        full = set_graph
    elif (
        not specification.group_required
        and specification.attribute in set(policy["enabled_attribute_constraints"])
    ):
        full = attribute
    else:
        full = minimal

    selections = {
        MINIMAL_SPECIFICATION: minimal,
        ATTRIBUTE_GRAPH: attribute,
        SET_GRAPH: set_graph,
        RELATION_GRAPH: relation,
        FULL_GRAPH_REFINED: full,
    }
    return specification, {
        method: _metric_record(sample, answer, selection, method) for method, selection in selections.items()
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0, "evidence_precision": 0.0, "evidence_recall": 0.0, "evidence_f1": 0.0, "zerr": 0.0}
    rows = [
        {
            "evidence_precision": float(record["evidence_precision"]),
            "evidence_recall": float(record["evidence_recall"]),
            "evidence_f1": float(record["evidence_f1"]),
            "zero_evidence_recall_rate": float(record["zerr"]),
        }
        for record in records
    ]
    result = aggregate_rows(rows)
    return {
        "n": len(records),
        "evidence_precision": result["evidence_precision"],
        "evidence_recall": result["evidence_recall"],
        "evidence_f1": result["evidence_f1"],
        "zerr": result["zero_evidence_recall_rate"],
    }


def _summarize(rows: list[dict[str, Any]], sources: tuple[str, ...]) -> dict[str, Any]:
    report = {}
    for dataset in ("totaltext", "ctw1500"):
        for source in sources:
            subset = [row for row in rows if row["dataset"] == dataset and row["source"] == source]
            strata = sorted({row["reported_query_stratum"] for row in subset})
            report[f"{dataset}|{source}"] = {
                "overall": {method: _aggregate([row["methods"][method] for row in subset]) for method in METHODS},
                "by_reported_query_stratum": {
                    stratum: {
                        method: _aggregate(
                            [row["methods"][method] for row in subset if row["reported_query_stratum"] == stratum]
                        )
                        for method in METHODS
                    }
                    for stratum in strata
                },
            }
    return report


def _evaluate_samples(
    dataset: str,
    samples: list[TextEvidenceSample],
    *,
    project_root: Path,
    asset_root: Path,
    source_names: tuple[str, ...],
    policy: dict[str, Any],
    sample_id_adapter: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    paths = asset_paths(asset_root)[dataset]
    candidates = adapt_candidate_index(
        candidate_index(paths["candidates"]), dataset, sample_id_adapter
    )
    proposals = load_proposals(proposal_paths(project_root, asset_root, dataset))
    thresholds = load_config(project_root / "configs" / f"hyperteg_{dataset}_noise.yaml").get("thresholds", {})
    weights = frozen_selection_weights(thresholds)
    gamma_h = float(thresholds.get("gamma_h", 1.0))
    selected_samples = samples[:limit] if limit is not None else samples
    rows = []
    for index, sample in enumerate(selected_samples, start=1):
        nodes = candidates.get(sample.sample_id, [])
        for source in source_names:
            answer = proposals[source][sample.sample_id].answer_text
            specification, methods = _evaluate_one(
                sample,
                nodes,
                answer,
                thresholds=thresholds,
                weights=weights,
                gamma_h=gamma_h,
                policy=policy,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "sample_id": sample.sample_id,
                    "image_id": sample.image_id,
                    "source": source,
                    "reported_query_stratum": sample.task_type,
                    "question": sample.question,
                    "specification": specification.to_dict(),
                    "methods": methods,
                }
            )
        if index % 500 == 0:
            print(f"[{dataset}] {index}/{len(selected_samples)}", flush=True)
    return rows


def _evaluate_rewrites(
    rewrites: list[dict[str, Any]],
    *,
    project_root: Path,
    asset_root: Path,
    source_names: tuple[str, ...],
    policy: dict[str, Any],
    sample_id_adapter: str,
) -> list[dict[str, Any]]:
    output = []
    for dataset in ("totaltext", "ctw1500"):
        paths = asset_paths(asset_root)[dataset]
        samples = adapt_samples(load_text_evidence_samples(paths["benchmark"]), sample_id_adapter)
        by_id = {sample.sample_id: sample for sample in samples}
        split = make_image_disjoint_split(samples, validation_fraction=0.2, seed=20260721)
        test_ids = set(split.test_sample_ids)
        rewritten = []
        ood_ids = {}
        for row in rewrites:
            if row.get("dataset") != dataset:
                continue
            sample_id = str(row["sample_id"])
            if sample_id not in test_ids:
                raise ValueError(f"Rewrite outside fixed test split: {row['ood_id']}")
            source = by_id[sample_id]
            sample = replace(source, question=str(row["natural_paraphrase"]))
            rewritten.append(sample)
            ood_ids[sample_id] = str(row["ood_id"])
        rows = _evaluate_samples(
            dataset,
            rewritten,
            project_root=project_root,
            asset_root=asset_root,
            source_names=source_names,
            policy=policy,
            sample_id_adapter=sample_id_adapter,
        )
        for row in rows:
            row["ood_id"] = ood_ids[row["sample_id"]]
        output.extend(rows)
    return output


def run(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    asset_root = Path(args.asset_root)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Refusing non-empty output directory: {output_dir}. Pass --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_names = tuple(args.sources) if args.sources else FIXED_VLM_SOURCES

    policy, calibration = _calibrate(project_root, asset_root, args.sample_id_adapter)
    _write_json(output_dir / "protocol" / "validation_policy.json", calibration)
    print("[calibration]", json.dumps(policy, ensure_ascii=False), flush=True)

    main_rows = []
    for dataset, paths in asset_paths(asset_root).items():
        samples = adapt_samples(load_text_evidence_samples(paths["benchmark"]), args.sample_id_adapter)
        split = make_image_disjoint_split(samples, validation_fraction=0.2, seed=20260721)
        test_ids = set(split.test_sample_ids)
        test_samples = [sample for sample in samples if sample.sample_id in test_ids]
        rows = _evaluate_samples(
            dataset,
            test_samples,
            project_root=project_root,
            asset_root=asset_root,
            source_names=source_names,
            policy=policy,
            sample_id_adapter=args.sample_id_adapter,
            limit=args.limit_per_dataset,
        )
        main_rows.extend(rows)
    _write_jsonl(output_dir / "predictions" / "test_rows.jsonl", main_rows)
    _write_json(output_dir / "metrics" / "test_summary.json", _summarize(main_rows, source_names))

    rewrite_rows = []
    if not args.skip_rewrites:
        rewrites = _held_out_rewrites(Path(args.paraphrase_source))
        rewrite_rows = _evaluate_rewrites(
            rewrites,
            project_root=project_root,
            asset_root=asset_root,
            source_names=source_names,
            policy=policy,
            sample_id_adapter=args.sample_id_adapter,
        )
        _write_jsonl(output_dir / "predictions" / "held_out_rewrite_rows.jsonl", rewrite_rows)
        _write_json(output_dir / "metrics" / "held_out_rewrite_summary.json", _summarize(rewrite_rows, source_names))

    _write_json(
        output_dir / "manifest.json",
        {
            "experiment": "graph_refinement_over_minimal_specification_v1",
            "minimal_framework": "question-literal group selection, confidence-bounded sets, existing relation pairs, and answer-lexical direct selection",
            "policy": policy,
            "methods": list(METHODS),
            "test_rows": len(main_rows),
            "held_out_rewrite_rows": len(rewrite_rows),
            "new_vlm_inference": False,
            "new_ocr_inference": False,
            "sample_id_adapter": args.sample_id_adapter,
            "candidate_level_training": False,
            "stored_task_label_used_for_inference": False,
        },
    )
    print(f"[complete] test_rows={len(main_rows)} rewrite_rows={len(rewrite_rows)}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Evaluate graph refinements over the minimal specification framework.")
    parser.add_argument("--project_root", default=str(release_root))
    parser.add_argument(
        "--asset_root",
        default=str(release_root / "data" / "artifacts"),
    )
    parser.add_argument(
        "--paraphrase_source",
        default=str(release_root / "data" / "artifacts" / "controlled_rewrites" / "parser_rows.jsonl"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(release_root / "results" / "runs" / "graph_refinement"),
    )
    parser.add_argument("--limit_per_dataset", type=int)
    parser.add_argument("--skip_rewrites", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=FIXED_VLM_SOURCES)
    parser.add_argument(
        "--sample_id_adapter",
        "--sample-id-adapter",
        dest="sample_id_adapter",
        choices=ADAPTER_CHOICES,
        default="none",
        help="Explicit in-memory sample-ID compatibility adapter for a versioned asset bundle.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
