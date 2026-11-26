"""Public seam: raw synthetic text to the Knowledge Graph for every arm."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from project2_from_project1.src.clinical_documents import Span, load_jsonl
from project2_from_project1.src.entity_recognition.corpus import RawDocument
from project2_from_project1.src.entity_recognition.crf_model import METHOD, MODEL_VERSION, NonFiniteTrainingError, TrainingDiagnostics
from project2_from_project1.src.run_manifest import sha256_file
from project2_from_project1.src.relation_candidates import logical_patient_id
from project2_from_project1.src.relation_evaluation import load_supervised_candidates
from project2_from_project1.src.study_pipeline import run_full_study
from project2_from_project1.src.supervised_contracts import EntityPrediction, load_contract_jsonl
from project2_from_project1.src.synthetic_fixture import make_synthetic_workspace

END_TO_END = ("dictionary+rules", "dictionary+knn", "crf+rules", "crf+knn")


def _exploding_fit(documents, config):
    raise NonFiniteTrainingError("semi-Markov CRF objective or gradient is not finite",
                                 {"function_evaluations": 1, "objective_finite": False, "gradient_finite": False})


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    workspace = make_synthetic_workspace(root / "workspace")
    manifest = run_full_study(workspace.corpus_jsonl, workspace.adjudication_jsonl, workspace.frozen_dataset,
                              root / "output", max_iterations=20)
    return workspace, root / "output", manifest


def test_every_arm_runs_from_raw_text_to_graph_with_valid_contracts(study):
    workspace, output, manifest = study
    assert set(manifest["arms"]) == {*END_TO_END, "gold+rules", "gold+knn"}
    for arm in END_TO_END:
        assert manifest["arms"][arm]["role"] == "end_to_end"
        assert manifest["arms"][arm]["completed_folds"] == [1, 2] and manifest["arms"][arm]["failed_folds"] == []
    assert manifest["arms"]["gold+knn"]["role"] == "diagnostic_ceiling"
    for fold in ("fold-01", "fold-02"):
        load_contract_jsonl(output / "entities" / "dictionary" / fold / "predictions.jsonl", "entity")
        load_contract_jsonl(output / "entities" / "crf" / fold / "outer" / "predictions.jsonl", "entity")
        for recognizer in ("dictionary", "crf"):
            candidates = load_contract_jsonl(output / "relations" / "candidates" / recognizer / fold / "candidates.jsonl", "candidate")
            assert candidates and all("label" not in item.to_dict() for item in candidates)
        for arm in ("dictionary-rules", "dictionary-knn", "crf-rules", "crf-knn"):
            graph = load_contract_jsonl(output / "graph" / arm / fold / "graph.jsonl", "graph")
            assert {item.layer for item in graph} == {"mention", "concept"}


def test_root_manifest_references_every_child_artifact_and_never_the_test_partition(study):
    workspace, output, manifest = study
    files = {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()} - {"manifest.json"}
    assert set(manifest["artifact_hashes"]) == files
    for name, digest in manifest["artifact_hashes"].items():
        assert sha256_file(output / name) == digest
    assert manifest["git"]["commit"] and manifest["dependencies"]["packages"]["torch"]
    assert set(manifest["stage_seconds"]) == {"gold_projection", "entity_recognition", "relations", "graph"}
    assert [item["fold"] for item in manifest["partitions"]] == [1, 2]
    assert manifest["test_partition_read"] is False
    test_ids = json.loads((workspace.frozen_dataset / "manifest.json").read_text(encoding="utf-8"))["partitions"]["test_document_ids"]
    for path in (output / "entities").rglob("predictions.jsonl"):
        assert not any(json.loads(line)["document_id"] in test_ids for line in path.read_text(encoding="utf-8").splitlines())


def test_rerun_is_deterministic(study, tmp_path):
    workspace, output, manifest = study
    again = run_full_study(workspace.corpus_jsonl, workspace.adjudication_jsonl, workspace.frozen_dataset,
                           tmp_path / "again", max_iterations=20)
    stable = [name for name in manifest["artifact_hashes"]
              if name.endswith(("predictions.jsonl", "candidates.jsonl", "graph.jsonl", "gold-projection.jsonl"))]
    assert stable
    for name in stable:
        assert again["artifact_hashes"][name] == manifest["artifact_hashes"][name], name


def test_non_finite_crf_fails_only_its_arms_without_fallback(tmp_path):
    workspace = make_synthetic_workspace(tmp_path / "workspace")
    manifest = run_full_study(workspace.corpus_jsonl, workspace.adjudication_jsonl, workspace.frozen_dataset,
                              tmp_path / "output", max_iterations=20, crf_fit=_exploding_fit)
    for arm in ("crf+rules", "crf+knn"):
        assert manifest["arms"][arm]["failed_folds"] == [1, 2] and manifest["arms"][arm]["relation_macro_f1"] is None
    for arm in ("dictionary+rules", "dictionary+knn", "gold+rules", "gold+knn"):
        assert manifest["arms"][arm]["completed_folds"] == [1, 2]
    outer = tmp_path / "output" / "entities" / "crf" / "fold-01" / "outer"
    assert json.loads((outer / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed_non_finite"
    assert not (outer / "predictions.jsonl").exists()
    assert not (tmp_path / "output" / "relations" / "candidates" / "crf").exists()
    relations = json.loads((tmp_path / "output" / "relations" / "summary.json").read_text(encoding="utf-8"))
    assert relations["arms"]["crf+knn"]["folds"][0]["status"] == "skipped_failed_recognizer"
    assert relations["arms"]["crf+knn"]["folds"][0]["recognizer_status"] == "failed_non_finite"


def test_crf_oof_relation_training_uses_disjoint_predictions_of_outer_training_documents(tmp_path):
    workspace = make_synthetic_workspace(tmp_path / "workspace")
    output = tmp_path / "output"
    manifest = run_full_study(
        workspace.corpus_jsonl, workspace.adjudication_jsonl, workspace.frozen_dataset, output,
        folds=[1], max_iterations=20, relation_training="crf-oof",
    )
    assert manifest["configuration"]["relation_training"] == "crf-oof"
    partition = manifest["partitions"][0]
    outer_train = set(partition["train_document_ids"])
    classifier = json.loads((output / "relations" / "knn" / "fold-01" / "crf" / "manifest.json").read_text(encoding="utf-8"))
    training = classifier["training"]
    assert training["source"] == "crf-oof"
    assert set(training["train_document_ids"]) == outer_train
    predicted_ids = []
    assert len(training["oof_folds"]) >= 2
    for subfold in training["oof_folds"]:
        fitted = set(subfold["train_document_ids"])
        predicted = set(subfold["prediction_document_ids"])
        assert fitted and predicted
        assert fitted.isdisjoint(predicted)
        assert fitted | predicted == outer_train
        predicted_ids.extend(subfold["prediction_document_ids"])
    assert Counter(predicted_ids) == Counter({document_id: 1 for document_id in outer_train})

    entities_path = output / training["entity_predictions_path"]
    candidates_path = output / training["candidates_path"]
    entities = load_contract_jsonl(entities_path, "entity")
    candidates = load_supervised_candidates(candidates_path)
    assert entities and candidates
    assert {item.document_id for item in entities} <= outer_train
    assert {item.document_id for item in candidates} <= outer_train
    predicted_endpoints = {(item.document_id, item.prediction_id, item.canonical_type) for item in entities}
    for candidate in candidates:
        for side in ("source", "target"):
            endpoint = getattr(candidate, f"{side}_id")
            kind = getattr(candidate, f"{side}_type")
            if kind == "Patient":
                assert endpoint == logical_patient_id(candidate.document_id)
            else:
                assert (candidate.document_id, endpoint, kind) in predicted_endpoints
    assert classifier["training_examples"] == len(candidates)


def test_crf_oof_labels_require_exact_predicted_endpoint_spans_and_types(tmp_path):
    workspace = make_synthetic_workspace(tmp_path / "workspace")
    scripted_predictions, expected_labels = {}, {}
    for document in load_jsonl(workspace.corpus_jsonl):
        predictions = []
        sentences = RawDocument(document.document_id, document.text).sentences
        for index, mention in enumerate(document.mentions):
            span, kind = mention.spans[0], mention.canonical_type
            # Fixture order: factor, two positive findings, modifier, negated finding,
            # condition, caused finding. Corrupt different mentions without overlap.
            if index == 2:
                span = Span(span.start + 1, span.end)
            if index == 4:
                kind = "Factor"
            sentence_index = next(i for i, sentence in enumerate(sentences)
                                  if sentence.span.start <= span.start < span.end <= sentence.span.end)
            prediction = EntityPrediction(document.document_id, span, kind, sentence_index, METHOD, MODEL_VERSION)
            predictions.append(prediction)
            if index in (1, 2, 4):
                expected_labels[(document.document_id, prediction.prediction_id)] = (
                    "HAS_FINDING" if index == 1 else "NO_RELATION"
                )
        scripted_predictions[document.document_id] = tuple(predictions)

    class ScriptedRecognizer:
        vocabulary = SimpleNamespace(summary=lambda: {"features": 0})

        def __init__(self, training_ids):
            self.training_ids = set(training_ids)

        def predict(self, documents):
            result = []
            for document in documents:
                assert isinstance(document, RawDocument)
                assert document.document_id not in self.training_ids
                result.extend(scripted_predictions[document.document_id])
            return tuple(result)

        def to_dict(self):
            return {"fixture": "scripted exact, wrong-boundary and wrong-type predictions"}

    def scripted_fit(documents, config):
        model = ScriptedRecognizer(document.document_id for document in documents)
        diagnostics = TrainingDiagnostics(True, "synthetic fixture", 0, 0, 0.0, 0.0, 0.0, 0)
        return model, diagnostics

    output = tmp_path / "output"
    run_full_study(workspace.corpus_jsonl, workspace.adjudication_jsonl, workspace.frozen_dataset, output,
                   folds=[1], relation_training="crf-oof", crf_fit=scripted_fit)
    classifier = json.loads((output / "relations" / "knn" / "fold-01" / "crf" / "manifest.json").read_text(encoding="utf-8"))
    candidates = load_supervised_candidates(output / classifier["training"]["candidates_path"])
    observed = {(item.document_id, item.target_id): item.label.value for item in candidates if item.source_type == "Patient"}
    for document_id in classifier["training"]["train_document_ids"]:
        for key, expected in expected_labels.items():
            if key[0] == document_id:
                assert observed[key] == expected
