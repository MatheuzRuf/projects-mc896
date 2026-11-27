import json
import subprocess
import sys

import pytest
from project2_from_project1.src.clinical_documents import CanonicalRelation
from project2_from_project1.src.entity_recognition import SemiMarkovCRF
from project2_from_project1.src.entity_recognition.crf_features import FeatureVocabulary
from project2_from_project1.src.entity_recognition.crf_model import LABELS
from project2_from_project1.tests.test_ngram_pipeline import _candidate, _document
from project2_from_project1.src.clinical_documents import write_jsonl
from project2_from_project1.src.supervised_contracts import write_contract_jsonl
from project3.src.case_search import CaseSearch, graph_from_text
from project3.tests.test_graph_embedding_cli import _node


def test_search_orders_ties_excludes_self_and_explains_overlap():
    search = CaseSearch([_node("b", "Finding", "fever"), _node("a", "Finding", "fever"),
                         _node("none", "Finding", "rash")])
    results = search.search_case("a")
    assert [item["document_id"] for item in results] == ["b"]
    assert results[0]["score"] == 1.0
    assert results[0]["evidence"][0]["feature"] == ["node", "Finding", "fever"]
    assert search.search_graph([_node("query", "Finding", "unknown")]) == []


def test_text_flows_through_real_crf_and_relation_classifier():
    training = _document(1, "severe pain today")
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    model.start[LABELS.index("Finding")] = 2.0
    graph = graph_from_text("pain", "query", model, [training],
                            [_candidate(training, CanonicalRelation.HAS_FINDING)], n_neighbors=1)
    search = CaseSearch([_node("case", "Finding", "pain")], include_relations=False)
    assert search.search_graph(graph)[0]["document_id"] == "case"
    assert any(getattr(item, "canonical_relation", None) == CanonicalRelation.HAS_FINDING for item in graph)


@pytest.mark.parametrize("neighbors,order", [(0, 1), (True, 1), (1, 0), (1, 4)])
def test_text_rejects_invalid_configuration_even_without_predictions(neighbors, order):
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    with pytest.raises(ValueError):
        graph_from_text("pain", "query", model, [], [], n_neighbors=neighbors, maximum_ngram_order=order)


def test_text_rejects_empty_relation_training_even_without_predictions():
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    with pytest.raises(ValueError, match="training candidates"):
        graph_from_text("pain", "query", model, [], [])


def test_text_cli_end_to_end(tmp_path):
    training = _document(1, "severe pain today")
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    model.start[LABELS.index("Finding")] = 2.0
    (tmp_path / "model.json").write_text(json.dumps(model.to_dict()), encoding="utf-8")
    (tmp_path / "query.txt").write_text("pain", encoding="utf-8")
    (tmp_path / "candidates.jsonl").write_text(json.dumps(_candidate(training, CanonicalRelation.HAS_FINDING).to_dict()) + "\n", encoding="utf-8")
    write_jsonl([training], tmp_path / "corpus.jsonl")
    write_contract_jsonl([_node("case", "Finding", "pain")], tmp_path / "index.jsonl")
    run = subprocess.run([sys.executable, "-m", "project3.scripts.search_cases", "--index", str(tmp_path / "index.jsonl"),
        "--query-text-file", str(tmp_path / "query.txt"), "--model", str(tmp_path / "model.json"),
        "--training-corpus", str(tmp_path / "corpus.jsonl"), "--training-candidates", str(tmp_path / "candidates.jsonl"),
        "--neighbors", "1", "--entity-only"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["query_type"] == "text_crf_ngram_knn"
    assert result["results"][0]["document_id"] == "case"
    assert result["input_sha256"][str(tmp_path / "model.json")]
