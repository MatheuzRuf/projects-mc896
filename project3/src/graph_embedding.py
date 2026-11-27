"""Interpretable, shared graph vectors from v2 concept nodes and directed edges."""
from __future__ import annotations

import json
import math
from numbers import Real
from typing import Iterable

from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize

from project2_from_project1.src.supervised_contracts import GraphEdge, GraphNode
from project2_from_project1.src.supervised_graph import normalize_surface


def _feature(*parts):
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


def _documents(records: Iterable[GraphNode | GraphEdge], include_relations: bool, edge_weight: float):
    documents, nodes, edges = {}, {}, []
    node_ids, edge_ids, concepts = set(), set(), set()
    for record in records:
        if not isinstance(record, (GraphNode, GraphEdge)):
            raise TypeError("graph records must be GraphNode or GraphEdge instances")
        documents.setdefault(record.document_id, {})
        if isinstance(record, GraphNode):
            if record.node_id in node_ids:
                raise ValueError("duplicate graph node ID")
            node_ids.add(record.node_id)
            if record.layer != "concept":
                continue
            key = (record.document_id, record.node_id)
            if record.canonical_type == "Patient":
                identity = ("Patient", None)
            else:
                surface = record.normalized_surface
                if not surface or normalize_surface(surface) != surface:
                    raise ValueError("concept surface must be normalized and non-empty")
                identity = (record.canonical_type, surface)
                concept = (record.document_id, *identity)
                if concept in concepts:
                    raise ValueError("duplicate typed concept in document")
                concepts.add(concept)
                documents[record.document_id][_feature("node", *identity)] = 1.0
            nodes[key] = identity
        else:
            if record.edge_id in edge_ids:
                raise ValueError("duplicate graph edge ID")
            edge_ids.add(record.edge_id)
            if record.layer == "concept":
                edges.append(record)
    for edge in edges:
        try:
            source = nodes[(edge.document_id, edge.source_id)]
            target = nodes[(edge.document_id, edge.target_id)]
        except KeyError as error:
            raise ValueError("concept edge endpoint must exist in the same document and layer") from error
        if include_relations:
            documents[edge.document_id][_feature("edge", *source, edge.canonical_relation.value, *target)] = edge_weight
    ids = tuple(sorted(documents))
    return ids, [documents[item] for item in ids]


class GraphEmbedder:
    """Fit the explicit vocabulary on an index; transform without changing it."""

    def __init__(self, vectorizer: DictVectorizer, include_relations: bool, edge_weight: float):
        self.vectorizer = vectorizer
        self.include_relations = include_relations
        self.edge_weight = edge_weight

    @classmethod
    def fit(cls, records: Iterable[GraphNode | GraphEdge], *, include_relations: bool = True, edge_weight: float = 1.0):
        if not isinstance(include_relations, bool):
            raise TypeError("include_relations must be a bool")
        if isinstance(edge_weight, bool) or not isinstance(edge_weight, Real) or not math.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError("edge_weight must be a finite non-negative number")
        ids, features = _documents(records, include_relations, float(edge_weight))
        if not ids:
            raise ValueError("index must contain at least one document")
        vectorizer = DictVectorizer(sparse=True, sort=True)
        vectorizer.fit(features)
        return cls(vectorizer, include_relations, float(edge_weight))

    def transform(self, records: Iterable[GraphNode | GraphEdge]) -> tuple[tuple[str, ...], csr_matrix]:
        ids, features = _documents(records, self.include_relations, self.edge_weight)
        if not ids:
            return ids, csr_matrix((0, len(self.vectorizer.vocabulary_)), dtype=float)
        matrix = self.vectorizer.transform(features).tocsr()
        if matrix.shape[1]:
            matrix = normalize(matrix, norm="l2", copy=False).tocsr()
        return ids, matrix
