"""Synthetic end-to-end comparison: shared partitions, gold relations, graph v2.

The real P2 study supplies version A and the flat projection. The injected
encoder removes checkpoint/download requirements only; BIO fitting, relation
classification and graph projection remain real. There is no accuracy gate.
"""

import hashlib
from importlib import import_module
import json

import numpy as np
import pytest

from project2_from_project1.src.entity_recognition.corpus import RawDocument
from project2_from_project1.src.run_manifest import sha256_file
from project2_from_project1.src.study_pipeline import run_full_study
from project2_from_project1.src.supervised_contracts import load_contract_jsonl
from project2_from_project1.src.synthetic_fixture import make_synthetic_workspace


class SyntheticFrozenEncoder:
    """Token-derived deterministic embeddings without annotations or fitting."""

    model_id = "synthetic-token-hash-v1"

    def __init__(self):
        self.document_ids = set()

    def encode(self, document: RawDocument) -> tuple[np.ndarray, ...]:
        assert isinstance(document, RawDocument)
        self.document_ids.add(document.document_id)
        matrices = []
        for sentence in document.sentences:
            matrix = np.zeros((len(sentence.tokens), 128), dtype=np.float32)
            for row, token in enumerate(sentence.tokens):
                surface = document.text[token.span.start:token.span.end].casefold()
                bucket = int.from_bytes(hashlib.sha256(surface.encode("utf-8")).digest()[:4], "big") % 128
                matrix[row, bucket] = 8.0
            matrices.append(matrix)
        return tuple(matrices)


def _hash_tree(directory):
    return {path.relative_to(directory).as_posix(): sha256_file(path)
            for path in directory.rglob("*") if path.is_file()}


def test_both_versions_share_gold_relation_training_and_emit_v2_graphs_without_touching_sources(tmp_path):
    # Fail quickly at the missing product seam; do not run a CRF study for an
    # API that does not exist. External dependency errors remain distinguishable.
    try:
        module = import_module("project3.src.extraction_study")
    except ModuleNotFoundError as error:
        if error.name in {"project3", "project3.src", "project3.src.extraction_study"}:
            pytest.fail("Version comparison API is not implemented: project3.src.extraction_study")
        raise

    source = tmp_path / "source"
    workspace = make_synthetic_workspace(source)
    frozen = json.loads((workspace.frozen_dataset / "manifest.json").read_text(encoding="utf-8"))
    expected_partition = next(row for row in frozen["partitions"]["folds"] if row["fold"] == 1)
    test_ids = set(frozen["partitions"]["test_document_ids"])
    assert test_ids
    source_hashes = _hash_tree(source)
    p2 = tmp_path / "p2"
    p2_manifest = run_full_study(
        workspace.corpus_jsonl, workspace.adjudication_jsonl, workspace.frozen_dataset,
        p2, folds=[1], max_iterations=5, relation_training="gold",
    )
    p2_hashes = _hash_tree(p2)
    output = tmp_path / "comparison"
    encoder = SyntheticFrozenEncoder()

    manifest = module.run_extraction_comparison(
        workspace.corpus_jsonl, p2 / "gold" / "gold-projection.jsonl", p2 / "gold" / "manifest.json",
        workspace.frozen_dataset, p2 / "entities", None, output, folds=[1], encoder=encoder,
    )

    assert manifest == json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["partitions"] == p2_manifest["partitions"] == [expected_partition]
    assert manifest["test_partition_read"] is False
    assert len(manifest["folds"]) == 1
    fold = manifest["folds"][0]
    assert fold["fold"] == 1
    assert fold["train_document_ids"] == expected_partition["train_document_ids"]
    assert fold["validation_document_ids"] == expected_partition["validation_document_ids"]
    assert fold["relation_training"]["source"] == "gold"
    assert fold["relation_training"]["candidates_sha256"] == sha256_file(
        workspace.frozen_dataset / "fold-01-train.jsonl")
    assert set(fold["versions"]) == {"A", "B"}
    validation_ids = set(expected_partition["validation_document_ids"])
    for version in fold["versions"].values():
        entities = load_contract_jsonl(output / version["entities"], "entity")
        graph_path = output / version["graph"]
        graph = load_contract_jsonl(graph_path, "graph")
        assert entities and graph
        assert {item.document_id for item in entities} <= validation_ids
        assert {item.document_id for item in graph} == validation_ids
        assert {item.layer for item in graph} == {"mention", "concept"}
        assert all(json.loads(line)["schema_version"] == 2
                   for line in graph_path.read_text(encoding="utf-8").splitlines())
        assert not test_ids & {item.document_id for item in (*entities, *graph)}
    assert encoder.document_ids
    assert encoder.document_ids <= (set(expected_partition["train_document_ids"]) | validation_ids)
    assert not encoder.document_ids & test_ids
    assert _hash_tree(source) == source_hashes
    assert _hash_tree(p2) == p2_hashes
