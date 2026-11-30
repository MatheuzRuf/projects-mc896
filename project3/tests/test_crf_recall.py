import json
import subprocess
import sys

import pytest

from project2_from_project1.src.entity_recognition import RawDocument, SemiMarkovCRF
from project2_from_project1.src.entity_recognition.crf_features import FeatureVocabulary
from project3.src import crf_recall
from project3.src.crf_recall import predict_with_outside_penalty


def test_zero_matches_baseline_and_penalty_changes_path():
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    document = RawDocument("case", "fever")
    assert predict_with_outside_penalty(model, [document], 0) == model.predict([document])
    result = predict_with_outside_penalty(model, [document], 1)
    assert len(result) == 1 and result[0].span.start == 0 and result[0].span.end == 5
    assert result[0].marginal_probability == pytest.approx(0.2)


def test_top_k_keeps_overlapping_segments_within_the_sentence_budget():
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 2), 2)
    document = RawDocument("case", "fever cough")
    # With all scores zero, there are 25 two-segment paths and 4 one-segment paths.
    ranked = crf_recall.predict_top_k(model, [document], top_k=9, min_marginal=0.03)
    assert len(ranked) == 9
    short, long = ranked[0], ranked[-1]
    assert (short.span.start, short.span.end, short.canonical_type) == (0, 5, "Condition")
    assert (long.span.start, long.span.end, long.canonical_type) == (0, 11, "Condition")
    assert short.marginal_probability == pytest.approx(5 / 29)
    assert long.marginal_probability == pytest.approx(1 / 29)
    assert not crf_recall.predict_top_k(model, [document], top_k=9, min_marginal=0.18)


def test_top_k_applies_the_limit_to_each_sentence():
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 2), 2)
    document = RawDocument("case", "Fever. Cough.")
    ranked = crf_recall.predict_top_k(model, [document], top_k=1, min_marginal=0)
    assert {item.sentence_index for item in ranked} == {0, 1}
    assert len(ranked) == 2


def test_top_k_zero_cutoff_keeps_valid_zero_marginals():
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 2), 2)
    model.start[0] = 1000
    document = RawDocument("case", "fever")
    ranked = crf_recall.predict_top_k(model, [document], top_k=8, min_marginal=0)
    assert len(ranked) == 4
    assert {item.marginal_probability for item in ranked} == {0}


@pytest.mark.parametrize("k, threshold", [(0, 0.1), (True, 0.1), (1, -0.1), (1, float("nan")), (1, 1.1)])
def test_top_k_rejects_invalid_parameters(k, threshold):
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    with pytest.raises(ValueError):
        crf_recall.predict_top_k(model, [], top_k=k, min_marginal=threshold)


@pytest.mark.parametrize("penalty", [-1, float("nan"), float("inf")])
def test_rejects_invalid_penalties(penalty):
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    with pytest.raises(ValueError):
        predict_with_outside_penalty(model, [RawDocument("case", "fever")], penalty)


def test_cli_records_penalty_and_input_provenance(tmp_path):
    model = SemiMarkovCRF(FeatureVocabulary.fit([], 1), 1)
    (tmp_path / "model.json").write_text(json.dumps(model.to_dict()), encoding="utf-8")
    (tmp_path / "corpus.jsonl").write_text(json.dumps({"document_id": "case", "text": "fever"}) + "\n", encoding="utf-8")
    output = tmp_path / "out"
    run = subprocess.run([sys.executable, "-m", "project3.scripts.run_crf_recall", "--model", str(tmp_path / "model.json"),
                          "--corpus", str(tmp_path / "corpus.jsonl"), "--document-ids", "case",
                          "--outside-penalty", "1", "--output-dir", str(output)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["outside_penalty"] == 1 and manifest["document_ids"] == ["case"]
    assert manifest["input_sha256"]["model"] and manifest["predictions_sha256"]
