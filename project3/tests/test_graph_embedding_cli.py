"""Graph-vector public edge cases and file entry point."""
import json
import subprocess
import sys

import numpy as np
from scipy.sparse import load_npz

from project2_from_project1.src.supervised_contracts import GraphNode, write_contract_jsonl
from project3.src.graph_embedding import GraphEmbedder


def _node(doc, kind, surface=None):
    return GraphNode(doc + ":" + kind, doc, "concept", kind,
                     {"method": "fixture", "model_version": "v1", "source_ids": ["fixture"]},
                     normalized_surface=surface)


def test_unknown_and_patient_only_cases_remain_zero_rows():
    embedder = GraphEmbedder.fit([_node("index", "Finding", "fever")])
    ids, matrix = embedder.transform([_node("empty", "Patient"), _node("unknown", "Finding", "novel")])
    assert ids == ("empty", "unknown")
    assert matrix.shape == (2, 1)
    assert matrix.nnz == 0
    empty_fit = GraphEmbedder.fit([_node("index", "Patient")])
    ids, matrix = empty_fit.transform([_node("case", "Finding", "fever")])
    assert ids == ("case",) and matrix.shape == (1, 0)


def test_cli_uses_one_vocabulary_and_writes_zero_rows(tmp_path):
    index, first, second = (tmp_path / name for name in ("index.jsonl", "a.jsonl", "b.jsonl"))
    write_contract_jsonl([_node("index", "Finding", "fever")], index)
    write_contract_jsonl([_node("same", "Finding", "fever")], first)
    write_contract_jsonl([_node("same", "Finding", "novel")], second)
    output = tmp_path / "vectors"
    run = subprocess.run([sys.executable, "-m", "project3.scripts.run_graph_embedding", "--index", str(index),
                          "--graphs", str(first), str(second), "--output-dir", str(output)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["transforms"][1]["zero_rows"] == 1
    assert json.loads((output / "graph-001-documents.json").read_text(encoding="utf-8")) == ["same"]
    np.testing.assert_allclose(load_npz(output / "graph-001.npz").toarray(), [[1.0]])
    np.testing.assert_allclose(load_npz(output / "graph-002.npz").toarray(), [[0.0]])
