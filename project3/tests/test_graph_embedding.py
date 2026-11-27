"""Graph-embedding seam: typed concepts survive IDs; relations add signal."""

from importlib import import_module

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from project2_from_project1.src.supervised_contracts import (
    GraphEdge,
    GraphNode,
    load_contract_jsonl,
    write_contract_jsonl,
)


def _case(document_id, relation):
    provenance = {"method": "synthetic", "model_version": "fixture-v1", "source_ids": ["synthetic-source"]}
    patient, fever, modifier = (f"{document_id}:{name}" for name in ("patient", "fever", "no"))
    nodes = [
        GraphNode(patient, document_id, "concept", "Patient", provenance),
        GraphNode(fever, document_id, "concept", "Finding", provenance, normalized_surface="fever"),
        GraphNode(modifier, document_id, "concept", "Modifier", provenance, normalized_surface="no"),
    ]
    source = patient if relation == "HAS_FINDING" else modifier
    return [*nodes, GraphEdge(f"{document_id}:edge", document_id, "concept", source, fever, relation, provenance)]


def test_relations_distinguish_same_concepts_while_document_ids_do_not(tmp_path):
    # Independent files validate every fit/transform input under the existing
    # JSONL v2 contract, including document-local edge endpoints.
    training_path, query_path = tmp_path / "training.jsonl", tmp_path / "query.jsonl"
    write_contract_jsonl([*_case("positive", "HAS_FINDING"), *_case("negated", "NEGATES")], training_path)
    write_contract_jsonl([
        *_case("positive", "HAS_FINDING"), *_case("negated", "NEGATES"),
        *_case("same-positive-new-id", "HAS_FINDING"),
    ], query_path)
    training = load_contract_jsonl(training_path, "graph")
    query = load_contract_jsonl(query_path, "graph")

    try:
        module = import_module("project3.src.graph_embedding")
    except ModuleNotFoundError as error:
        if error.name in {"project3", "project3.src", "project3.src.graph_embedding"}:
            pytest.fail("Graph embedding API is not implemented: project3.src.graph_embedding")
        raise

    for include_relations in (False, True):
        embedder = module.GraphEmbedder.fit(training, include_relations=include_relations, edge_weight=1.0)
        document_ids, vectors = embedder.transform(query)

        assert isinstance(document_ids, tuple)
        assert set(document_ids) == {"positive", "negated", "same-positive-new-id"}
        assert len(document_ids) == 3
        assert isinstance(vectors, csr_matrix)
        assert vectors.shape[0] == 3
        assert np.isfinite(vectors.data).all()
        rows = {document_id: vectors.getrow(index).toarray().ravel()
                for index, document_id in enumerate(document_ids)}
        np.testing.assert_allclose(rows["positive"], rows["same-positive-new-id"])
        if include_relations:
            assert not np.allclose(rows["positive"], rows["negated"])
        else:
            np.testing.assert_allclose(rows["positive"], rows["negated"])
