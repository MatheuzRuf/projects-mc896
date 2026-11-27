"""Compare the frozen P2 CRF and a frozen-encoder BIO recognizer by document fold."""
from __future__ import annotations

import json
from pathlib import Path

from project2_from_project1.src.clinical_documents import ClinicalDocument
from project2_from_project1.src.entity_recognition.corpus import RawDocument, join_gold_projection, load_document_folds
from project2_from_project1.src.entity_recognition.crf_model import METHOD as CRF_METHOD, MODEL_VERSION as CRF_VERSION
from project2_from_project1.src.entity_recognition.evaluation import evaluate_entities, training_vocabulary
from project2_from_project1.src.entity_recognition.run import verify_inputs
from project2_from_project1.src.gold_projection import FlatGoldDocument, SENTENCE_SEGMENTER_VERSION, TOKENIZER_VERSION
from project2_from_project1.src.ngrams.pipeline import train_and_predict_ngram_knn
from project2_from_project1.src.relation_candidates import generate_candidates, logical_patient_id
from project2_from_project1.src.relation_end_to_end import PATIENT, build_gold, evaluate_end_to_end
from project2_from_project1.src.relation_factorial import KNN_MAXIMUM_NGRAM_ORDER, KNN_N_NEIGHBORS
from project2_from_project1.src.relation_evaluation import load_supervised_candidates, write_relation_predictions
from project2_from_project1.src.run_manifest import dependency_versions, git_provenance, sha256_file
from project2_from_project1.src.supervised_contracts import load_contract_jsonl, write_contract_jsonl
from project2_from_project1.src.supervised_graph import build_gold_graph, build_predicted_graph, evaluate_graph
from project3.src.biomedbert import BiomedBertRecognizer, METHOD, MODEL_VERSION
from project3.src.biomedbert_encoder import checkpoint_hashes as snapshot_checkpoint


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _select(path, ids, cls):
    selected = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            identifier = record["document_id"]
            if identifier in ids:
                if identifier in selected:
                    raise ValueError("duplicate selected document")
                selected[identifier] = cls.from_dict(record)
    if set(selected) != ids:
        raise ValueError("selected documents are missing from an input")
    return selected


def run_extraction_comparison(corpus, projection, projection_manifest, frozen_dataset, crf_entity_study,
                              checkpoint, output_directory, *, folds=None, encoder=None):
    corpus, projection, projection_manifest, frozen, crf, output = map(
        Path, (corpus, projection, projection_manifest, frozen_dataset, crf_entity_study, output_directory))
    partition_path = frozen / "manifest.json"
    hashes = verify_inputs(corpus, projection, projection_manifest, partition_path)
    partition_manifest = json.loads(partition_path.read_text(encoding="utf-8"))
    all_folds = {item.index: item for item in load_document_folds(partition_manifest)}
    indexes = sorted(all_folds) if folds is None else sorted(folds)
    if not indexes or len(indexes) != len(set(indexes)) or not set(indexes) <= all_folds.keys():
        raise ValueError("folds must identify distinct frozen development folds")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty; choose a new directory")
    checkpoint_hashes = None
    if encoder is None:
        if checkpoint is None:
            raise ValueError("checkpoint is required unless an encoder is supplied")
        from project3.src.biomedbert_encoder import BiomedBertEncoder
        checkpoint_hashes = snapshot_checkpoint(checkpoint)
        encoder = BiomedBertEncoder(checkpoint)
        if checkpoint_hashes != snapshot_checkpoint(checkpoint):
            raise ValueError("checkpoint changed while loading")
    project_root = Path(__file__).resolve().parents[2]
    code_paths = sorted((project_root / "project2_from_project1" / "src").rglob("*.py"))
    code_paths += sorted((project_root / "project3" / "src").rglob("*.py"))
    code_paths += sorted((project_root / "project3" / "scripts").rglob("*.py"))
    code_hashes = {path.relative_to(project_root).as_posix(): sha256_file(path) for path in code_paths}
    external_hashes = {}
    for index in indexes:
        directory = crf / "crf" / f"fold-{index:02d}" / "outer"
        for path in (directory / "manifest.json", directory / "predictions.jsonl",
                     frozen / f"fold-{index:02d}-train.jsonl"):
            external_hashes[path] = sha256_file(path)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in indexes:
        fold = all_folds[index]
        train_ids, validation_ids = set(fold.train_document_ids), set(fold.validation_document_ids)
        ids = train_ids | validation_ids
        sources = _select(corpus, ids, ClinicalDocument)
        flat = _select(projection, ids, FlatGoldDocument)
        gold = join_gold_projection(sources.values(), flat.values())
        training = [gold[item] for item in sorted(train_ids)]
        validation = [gold[item] for item in sorted(validation_ids)]
        raw = [RawDocument(item, sources[item].text) for item in sorted(validation_ids)]
        directory = crf / "crf" / f"fold-{index:02d}" / "outer"
        a_manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        a_path = directory / "predictions.jsonl"
        expected_parts = {"train_document_ids": list(fold.train_document_ids),
                          "validation_document_ids": list(fold.validation_document_ids)}
        config = a_manifest.get("configuration", {})
        if (a_manifest.get("status") != "completed" or a_manifest.get("method") != CRF_METHOD
                or a_manifest.get("model_version") != CRF_VERSION or a_manifest.get("partitions") != expected_parts
                or any(a_manifest.get("artifact_hashes", {}).get(key) != value for key, value in hashes.items())
                or a_manifest.get("artifact_hashes", {}).get("predictions_jsonl_sha256") != sha256_file(a_path)
                or config.get("tokenizer_version") != TOKENIZER_VERSION
                or config.get("sentence_segmenter_version") != SENTENCE_SEGMENTER_VERSION):
            raise ValueError("CRF predictions do not match the requested fold and inputs")
        a = tuple(load_contract_jsonl(a_path, "entity"))
        if any(item.document_id not in validation_ids or item.method != CRF_METHOD or item.model_version != CRF_VERSION for item in a):
            raise ValueError("CRF prediction outside its validation partition or method")
        b = BiomedBertRecognizer.fit(training, encoder).predict(raw)
        entities = {"A": a, "B": b}
        candidates = {name: generate_candidates(raw, predictions) for name, predictions in entities.items()}
        train_path = frozen / f"fold-{index:02d}-train.jsonl"
        train_hash = sha256_file(train_path)
        if partition_manifest.get("artifact_hashes", {}).get(train_path.name) != train_hash:
            raise ValueError("relation training candidates do not match frozen fold")
        relation_training = load_supervised_candidates(train_path)
        if any(item.document_id not in train_ids for item in relation_training):
            raise ValueError("relation training candidate outside training partition")
        combined = [item for name in ("A", "B") for item in candidates[name]]
        run = train_and_predict_ngram_knn(sources.values(), relation_training, combined,
                    n_neighbors=KNN_N_NEIGHBORS, maximum_ngram_order=KNN_MAXIMUM_NGRAM_ORDER,
                    entity_predictions=(*a, *b))
        relations = {"A": run.predictions[:len(candidates["A"])], "B": run.predictions[len(candidates["A"]):]}
        valid_sources = [sources[item] for item in sorted(validation_ids)]
        valid_flat = [flat[item] for item in sorted(validation_ids)]
        gold_relations = build_gold(valid_sources, valid_flat)
        gold_graph, losses = build_gold_graph(valid_sources, valid_flat)
        surfaces, tokens = training_vocabulary(training)
        versions = {}
        for name in ("A", "B"):
            folder = output / f"fold-{index:02d}" / name
            folder.mkdir(parents=True, exist_ok=True)
            entity_file, candidate_file = folder / "entities.jsonl", folder / "candidates.jsonl"
            relation_file, graph_file = folder / "relations.jsonl", folder / "graph.jsonl"
            write_contract_jsonl(entities[name], entity_file)
            write_contract_jsonl(candidates[name], candidate_file)
            write_relation_predictions(relations[name], relation_file)
            graph = build_predicted_graph({item: sources[item].text for item in validation_ids},
                                          sorted(validation_ids), entities[name], relations[name])
            write_contract_jsonl(graph, graph_file)
            resolve = {(item.document_id, item.prediction_id): (item.span.start, item.span.end, item.canonical_type)
                       for item in entities[name]}
            resolve.update({(item, logical_patient_id(item)): PATIENT for item in validation_ids})
            recognized = {(item.document_id, resolve[(item.document_id, item.prediction_id)]) for item in entities[name]}
            candidate_keys = {(item.document_id, resolve[(item.document_id, item.source_id)],
                               resolve[(item.document_id, item.target_id)], item.candidate_relation.value)
                              for item in candidates[name]}
            metrics = {"entities": evaluate_entities(validation, entities[name], training_surfaces=surfaces, training_tokens=tokens),
                       "relations": evaluate_end_to_end(gold_relations, sorted(validation_ids), relations[name], resolve,
                                                        recognized_entities=recognized, candidates=candidate_keys),
                       "graph": evaluate_graph(gold_graph, graph), "gold_graph_projection_losses": losses}
            _write_json(folder / "metrics.json", metrics)
            versions[name] = {"entities": entity_file.relative_to(output).as_posix(),
                              "graph": graph_file.relative_to(output).as_posix(),
                              "candidates": candidate_file.relative_to(output).as_posix(),
                              "relations": relation_file.relative_to(output).as_posix(),
                              "metrics": (folder / "metrics.json").relative_to(output).as_posix(),
                              "artifact_hashes": {path.name: sha256_file(path) for path in
                                                  (entity_file, candidate_file, relation_file, graph_file, folder / "metrics.json")}}
        rows.append({"fold": index, **expected_parts, "versions": versions,
                     "relation_training": {"source": "gold", "candidates_sha256": train_hash, **run.manifest_dict()},
                     "crf_manifest_sha256": sha256_file(directory / "manifest.json")})
    if hashes != verify_inputs(corpus, projection, projection_manifest, partition_path):
        raise ValueError("input changed during comparison")
    if any(sha256_file(path) != digest for path, digest in external_hashes.items()):
        raise ValueError("CRF or relation training input changed during comparison")
    if checkpoint_hashes is not None and checkpoint_hashes != snapshot_checkpoint(checkpoint):
        raise ValueError("checkpoint changed during comparison")
    if any(sha256_file(project_root / name) != digest for name, digest in code_hashes.items()):
        raise ValueError("source code changed during comparison")
    manifest = {"schema_version": 1, "input_hashes": hashes, "encoder_model_id": encoder.model_id,
                "encoder_identity": getattr(encoder, "identity", {"model_id": encoder.model_id, "verified": False}),
                "checkpoint_hashes": checkpoint_hashes,
                "code_hashes": code_hashes, "git": git_provenance(project_root),
                "dependencies": dependency_versions(("numpy", "scipy", "scikit-learn", "torch", "transformers", "tokenizers", "safetensors")),
                "recognizer": {"method": METHOD, "model_version": MODEL_VERSION},
                "configuration": {"encoder_frozen": True, "encoder_local_files_only": checkpoint_hashes is not None,
                                  "subword_pooling": "mean", "windowing": "nonoverlapping canonical-token windows",
                                  "bio_head": "linear, zero initialized, LBFGS max_iter=100, L2=0.0001"},
                "partitions": [row for row in partition_manifest["partitions"]["folds"] if row["fold"] in indexes],
                "folds": rows, "test_partition_read": False}
    _write_json(output / "manifest.json", manifest)
    return manifest
