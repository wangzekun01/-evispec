from __future__ import annotations

from dataclasses import dataclass
import re

from hyperteg.data.schema import Hyperedge, TextNode
from hyperteg.hypergraph.utils import text_similarity
from hyperteg.query.parser import ParsedQuery, extract_anchor, extract_expected_count, tokenize
from hyperteg.query.semantic_parser import extract_attribute_extended, extract_relation_extended, has_explicit_counting_intent
from hyperteg.scoring.selector import lexical_answer_select, package_selection, top_confidence_select


FINAL_STRUCTURE_POLICY_VERSION = "evispec-structured-constraints-v1.0"
RELATION_FEATURE_ORDER = (
    "answer_similarity",
    "ocr_confidence",
    "direction_reliability",
    "proximity",
    "anchor_similarity",
)
FINAL_RELATION_WEIGHTS = (0.25, 0.0, 0.25, 1.0, 1.0)
FINAL_ATTRIBUTE_CONSTRAINTS = frozenset({"digits", "largest_area", "longest", "shortest"})
FINAL_SET_PREDICATES = frozenset({"digits"})


@dataclass(frozen=True)
class VerificationSpecification:
    """Query-derived requirements. No benchmark task label is an input."""

    text_required: bool
    relation_required: bool
    group_required: bool
    set_required: bool
    relation: str | None
    anchor: str | None
    attribute: str | None
    minimum_cardinality: int
    maximum_cardinality: int

    @property
    def compatibility_family(self) -> str:
        """Compatibility adapter for legacy graph primitives, derived from slots only."""
        if self.relation_required:
            return "spatial_relation"
        if self.set_required:
            return "counting"
        if self.group_required:
            return "evidence_selection"
        if self.attribute:
            return "attribute_retrieval"
        return "region_reading"

    def to_query(self, question: str) -> ParsedQuery:
        expected = self.maximum_cardinality if self.set_required and self.minimum_cardinality == self.maximum_cardinality else None
        return ParsedQuery(
            raw_question=question,
            task_type=self.compatibility_family,
            anchor_text=self.anchor,
            relation=self.relation,
            attribute=self.attribute,
            expected_evidence_count=expected,
            normalized_tokens=tokenize(question),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "text_required": self.text_required,
            "relation_required": self.relation_required,
            "group_required": self.group_required,
            "set_required": self.set_required,
            "relation": self.relation,
            "anchor": self.anchor,
            "attribute": self.attribute,
            "minimum_cardinality": self.minimum_cardinality,
            "maximum_cardinality": self.maximum_cardinality,
            "compatibility_family": self.compatibility_family,
        }


_GROUP_PATTERNS = (
    r"\bwhich\s+text\s+box\b",
    r"\bwhich\s+text\s+contains\b",
    r"\bselect\b",
    r"\bevidence\b",
    r"\blocate\s+the\s+text\s+box\b",
    r"\bwhere\s+in\s+the\s+image\b",
    r"\bselect\s+the\s+visible\s+occurrence\b",
    r"\bpoint\s+out\s+the\s+image\s+region\b",
    r"\btext\s+box\s+that\s+displays\b",
    r"\bcan\s+the\s+inscription\b",
)


def derive_specification(question: str, *, k_max: int) -> VerificationSpecification:
    """Extract active verification requirements from question text alone."""
    normalized = " ".join(question.lower().split())
    relation = extract_relation_extended(question)
    anchor = extract_anchor(question, relation)
    set_required = has_explicit_counting_intent(question)
    group_required = any(re.search(pattern, normalized) for pattern in _GROUP_PATTERNS)
    attribute = extract_attribute_extended(question)
    explicit_count = extract_expected_count(question)
    if set_required and explicit_count is not None:
        minimum, maximum = explicit_count, explicit_count
    elif set_required:
        minimum, maximum = 1, max(k_max, 1)
    else:
        minimum = maximum = 1
    has_quoted_anchor = bool(re.search(r"['\"][^'\"]+['\"]", question))
    return VerificationSpecification(
        text_required=True,
        # Region descriptors such as "upper-left" are not anchor-target
        # constraints. The benchmark and naturalized stress test reserve
        # quoted literals for explicit anchors.
        relation_required=bool(relation and has_quoted_anchor),
        group_required=group_required,
        set_required=set_required,
        relation=relation,
        anchor=anchor,
        attribute=attribute,
        minimum_cardinality=minimum,
        maximum_cardinality=maximum,
    )


def final_structure_policy() -> dict[str, object]:
    return {
        "version": FINAL_STRUCTURE_POLICY_VERSION,
        "relation_feature_order": list(RELATION_FEATURE_ORDER),
        "relation_weights": list(FINAL_RELATION_WEIGHTS),
        "attribute_constraints": sorted(FINAL_ATTRIBUTE_CONSTRAINTS),
        "set_predicates": sorted(FINAL_SET_PREDICATES),
        "empty_predicate_fallback": "all_readable_nodes",
        "selection": "frozen after image-disjoint validation-only policy selection",
    }


def _confidence(node: TextNode) -> float:
    return float(node.confidence) if node.confidence is not None else 0.0


def _package(
    nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    selected_nodes: list[TextNode],
    *,
    candidate_answer: str,
    weights: dict[str, float],
    gamma_h: float,
) -> dict:
    return package_selection(
        nodes,
        query,
        hyperedges,
        selected_nodes=selected_nodes,
        weights=weights,
        gamma_h=gamma_h,
        candidate_answer=candidate_answer,
    )


def _relation_selection(
    nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    *,
    candidate_answer: str,
    weights: dict[str, float],
    gamma_h: float,
) -> dict:
    by_id = {node.node_id: node for node in nodes}
    usable: list[tuple[TextNode, TextNode, Hyperedge, float]] = []
    for edge in hyperedges:
        if edge.edge_type != "relation" or edge.metadata.get("relation_type") != query.relation:
            continue
        anchor = by_id.get(str(edge.metadata.get("anchor_node_id", "")))
        target = by_id.get(str(edge.metadata.get("target_node_id", "")))
        if anchor is None or target is None:
            continue
        usable.append((anchor, target, edge, float(edge.metadata.get("distance", 0.0))))
    if not usable:
        selected = lexical_answer_select(nodes, candidate_answer, k=1)
        operation = "relation_lexical_fallback"
    else:
        max_distance = max(item[3] for item in usable) or 1.0
        best_by_target: dict[str, tuple[TextNode, float]] = {}
        for anchor, target, edge, distance in usable:
            features = (
                text_similarity(candidate_answer, target.text),
                _confidence(target),
                float(edge.metadata.get("reliability", edge.weight)),
                max(0.0, 1.0 - distance / max_distance),
                text_similarity(query.anchor_text or "", anchor.text),
            )
            score = sum(weight * value for weight, value in zip(FINAL_RELATION_WEIGHTS, features))
            current = best_by_target.get(target.node_id)
            if current is None or score > current[1]:
                best_by_target[target.node_id] = (target, score)
        selected = [max(best_by_target.values(), key=lambda item: item[1])[0]] if best_by_target else []
        operation = "relation_edge_constraints"
    selection = _package(
        nodes,
        query,
        hyperedges,
        selected,
        candidate_answer=candidate_answer,
        weights=weights,
        gamma_h=gamma_h,
    )
    selection.setdefault("metadata", {})["relation_feature_weights"] = list(FINAL_RELATION_WEIGHTS)
    selection["metadata"]["specification_operation"] = operation
    return selection


def _attribute_selection(
    nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    *,
    candidate_answer: str,
    weights: dict[str, float],
    gamma_h: float,
) -> dict:
    admissible_ids = {
        node_id
        for edge in hyperedges
        if edge.edge_type == "attribute_constraint" and edge.metadata.get("attribute") == query.attribute
        for node_id in edge.node_ids
    }
    admissible = [node for node in nodes if node.node_id in admissible_ids]
    selected = lexical_answer_select(admissible, candidate_answer, k=1) if admissible else lexical_answer_select(
        nodes, candidate_answer, k=1
    )
    selection = _package(
        nodes,
        query,
        hyperedges,
        selected,
        candidate_answer=candidate_answer,
        weights=weights,
        gamma_h=gamma_h,
    )
    selection.setdefault("metadata", {}).update(
        {
            "specification_operation": "attribute_constraint_edges" if admissible else "attribute_lexical_fallback",
            "admissible_node_count": len(admissible),
        }
    )
    return selection


def _set_selection(
    nodes: list[TextNode],
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    specification: VerificationSpecification,
    *,
    candidate_answer: str,
    weights: dict[str, float],
    gamma_h: float,
) -> dict:
    if query.attribute not in FINAL_SET_PREDICATES:
        selected = top_confidence_select(nodes, k=specification.maximum_cardinality)
        operation = "cardinality_bounded_readable_set"
        admissible_count = len(nodes)
    else:
        set_edges = [edge for edge in hyperedges if edge.edge_type == "counting"]
        admissible_ids = set(set_edges[0].node_ids) if set_edges else set()
        admissible = [node for node in nodes if node.node_id in admissible_ids]
        selected = sorted(admissible, key=_confidence, reverse=True)[: max(specification.maximum_cardinality, 1)]
        operation = "predicate_conditioned_set_edge"
        admissible_count = len(admissible)
    selection = _package(
        nodes,
        query,
        hyperedges,
        selected,
        candidate_answer=candidate_answer,
        weights=weights,
        gamma_h=gamma_h,
    )
    selection.setdefault("metadata", {}).update(
        {"specification_operation": operation, "admissible_node_count": admissible_count}
    )
    return selection


def _group_selection(
    nodes: list[TextNode],
    question: str,
    query: ParsedQuery,
    hyperedges: list[Hyperedge],
    *,
    candidate_answer: str,
    weights: dict[str, float],
    gamma_h: float,
) -> dict:
    quoted = next((" ".join(value.split()) for value in re.findall(r"['\"]([^'\"]+)['\"]", question) if value.strip()), None)
    selected = lexical_answer_select(nodes, quoted or candidate_answer, k=1)
    selection = _package(
        nodes,
        query,
        hyperedges,
        selected,
        candidate_answer=candidate_answer,
        weights=weights,
        gamma_h=gamma_h,
    )
    selection.setdefault("metadata", {}).update(
        {"specification_operation": "group_literal_constraint", "literal_extracted": quoted is not None}
    )
    return selection


def select_specification_conditioned(
    nodes: list[TextNode],
    question: str,
    hyperedges: list[Hyperedge],
    *,
    candidate_answer: str,
    k_max: int,
    weights: dict[str, float],
    gamma_h: float,
) -> tuple[VerificationSpecification, ParsedQuery, dict]:
    """Select evidence through typed constraints activated by the specification."""
    specification = derive_specification(question, k_max=k_max)
    query = specification.to_query(question)
    if specification.relation_required:
        selection = _relation_selection(
            nodes,
            query,
            hyperedges,
            candidate_answer=candidate_answer,
            weights=weights,
            gamma_h=gamma_h,
        )
    elif specification.set_required:
        selection = _set_selection(
            nodes,
            query,
            hyperedges,
            specification,
            candidate_answer=candidate_answer,
            weights=weights,
            gamma_h=gamma_h,
        )
    elif specification.group_required:
        selection = _group_selection(
            nodes,
            question,
            query,
            hyperedges,
            candidate_answer=candidate_answer,
            weights=weights,
            gamma_h=gamma_h,
        )
    elif specification.attribute in FINAL_ATTRIBUTE_CONSTRAINTS:
        selection = _attribute_selection(
            nodes,
            query,
            hyperedges,
            candidate_answer=candidate_answer,
            weights=weights,
            gamma_h=gamma_h,
        )
    else:
        selection = _package(
            nodes,
            query,
            hyperedges,
            lexical_answer_select(nodes, candidate_answer, k=1),
            candidate_answer=candidate_answer,
            weights=weights,
            gamma_h=gamma_h,
        )
        selection.setdefault("metadata", {})["specification_operation"] = "answer_lexical_compatibility"
    selection.setdefault("metadata", {})
    selection["metadata"].update(
        {
            "specification": specification.to_dict(),
            "structure_policy_version": FINAL_STRUCTURE_POLICY_VERSION,
        }
    )
    return specification, query, selection
