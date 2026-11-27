"""Version B seam tests with synthetic documents and no model downloads.

The held-out document has a different ID and entity surface from training.
Only training gold reaches fit; predict and the external encoder receive raw
documents. This fixture is a contract check, not a clinical accuracy benchmark.
"""

from importlib import import_module

import numpy as np
import pytest

from project2_from_project1.src.clinical_documents import Span
from project2_from_project1.src.entity_recognition.corpus import GoldEntityDocument, RawDocument
from project2_from_project1.src.gold_projection import FlatGoldMention
from project2_from_project1.src.supervised_contracts import EntityPrediction


class SyntheticEncoder:
    """Deterministic external boundary: one row per canonical token.

    Disjoint train/test words share geometry, allowing a trained BIO head to
    generalize without memorizing the training phrase. No gold enters encode.
    """

    model_id = "synthetic-frozen-encoder-v1"

    def encode(self, document: RawDocument) -> tuple[np.ndarray, ...]:
        assert isinstance(document, RawDocument)
        vectors = {
            "Alpha": (8.0, 0.0, 0.0), "Gamma": (8.0, 0.0, 0.0),
            "beta": (0.0, 8.0, 0.0), "delta": (0.0, 8.0, 0.0),
        }
        return tuple(
            np.asarray([
                vectors.get(document.text[token.span.start:token.span.end], (0.0, 0.0, 8.0))
                for token in sentence.tokens
            ], dtype=np.float32)
            for sentence in document.sentences
        )


def test_trained_bio_head_recognizes_unseen_multitoken_entity_at_original_offsets():
    raw_training = RawDocument("synthetic-train", "Seen. Alpha beta resolved.")
    training = GoldEntityDocument(
        raw_training.document_id, raw_training.text, raw_training.sentences,
        (FlatGoldMention(
            "synthetic-train", Span(6, 16), "Finding", 1, 0, 2,
            ("synthetic-gold-1",), None, (),
        ),),
    )
    held_out = RawDocument("synthetic-held-out", "Écho. Gamma  delta cleared.")

    # Keep collection operational while reporting the missing product seam
    # explicitly. A missing external dependency must retain its original error.
    try:
        module = import_module("project3.src.biomedbert")
    except ModuleNotFoundError as error:
        if error.name in {"project3", "project3.src", "project3.src.biomedbert"}:
            pytest.fail("Version B recognizer API is not implemented: project3.src.biomedbert")
        raise

    recognizer = module.BiomedBertRecognizer.fit([training], SyntheticEncoder())
    predictions = list(recognizer.predict([held_out]))

    assert all(isinstance(prediction, EntityPrediction) for prediction in predictions)
    assert [
        (prediction.document_id, prediction.span, prediction.canonical_type, prediction.sentence_index)
        for prediction in predictions
    ] == [("synthetic-held-out", Span(6, 18), "Finding", 1)]
    assert held_out.text[6:18] == "Gamma  delta"
    assert all(prediction.method and prediction.model_version for prediction in predictions)
