"""Frozen-encoder token classifier using the project's canonical BIO targets."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from project2_from_project1.src.clinical_documents import Span
from project2_from_project1.src.entity_recognition.corpus import EntityRecognitionError, GoldEntityDocument, RawDocument
from project2_from_project1.src.supervised_contracts import ENTITY_TYPES, EntityPrediction

METHOD = "biomedbert-bio"
MODEL_VERSION = "biomedbert-bio-v1"
LABELS = ("O", *(f"{prefix}-{kind}" for kind in sorted(ENTITY_TYPES) for prefix in ("B", "I")))


def _features(encoder, document: RawDocument, dimension: int | None = None):
    matrices = encoder.encode(document)
    if len(matrices) != len(document.sentences):
        raise EntityRecognitionError("encoder sentence count does not match canonical segmentation")
    result = []
    for sentence, matrix in zip(document.sentences, matrices):
        array = np.asarray(matrix)
        if array.ndim != 2 or array.shape[0] != len(sentence.tokens) or not array.shape[1]:
            raise EntityRecognitionError("encoder features must have one row per canonical token")
        if dimension is None:
            dimension = array.shape[1]
        if array.shape[1] != dimension or not np.isfinite(array).all():
            raise EntityRecognitionError("encoder feature dimensions differ or contain non-finite values")
        result.append(torch.tensor(array, dtype=torch.float64))
    return result, dimension


class BiomedBertRecognizer:
    """Train a linear BIO head; the supplied encoder remains frozen and external."""

    def __init__(self, encoder, weights: torch.Tensor, bias: torch.Tensor):
        self.encoder = encoder
        self.weights = weights.detach()
        self.bias = bias.detach()

    @classmethod
    def fit(cls, documents: Sequence[GoldEntityDocument], encoder):
        if not getattr(encoder, "model_id", None):
            raise EntityRecognitionError("encoder must declare its model_id")
        features, targets, dimension = [], [], None
        for document in sorted(documents, key=lambda item: item.document_id):
            if not isinstance(document, GoldEntityDocument):
                raise TypeError("training requires GoldEntityDocument instances")
            if document.raw().sentences != document.sentences:
                raise EntityRecognitionError("gold segmentation differs from the canonical tokenizer")
            matrices, dimension = _features(encoder, document.raw(), dimension)
            labels = [[0] * len(sentence.tokens) for sentence in document.sentences]
            for mention in document.mentions:
                if mention.canonical_type not in ENTITY_TYPES or not 0 <= mention.sentence_index < len(labels):
                    raise EntityRecognitionError("invalid gold mention type or sentence")
                row = labels[mention.sentence_index]
                if not 0 <= mention.token_start < mention.token_end <= len(row):
                    raise EntityRecognitionError("invalid gold mention token boundaries")
                sentence = document.sentences[mention.sentence_index]
                if (mention.span.start != sentence.tokens[mention.token_start].span.start or
                        mention.span.end != sentence.tokens[mention.token_end - 1].span.end or
                        any(row[mention.token_start:mention.token_end])):
                    raise EntityRecognitionError("gold mentions must be aligned and non-overlapping")
                row[mention.token_start] = LABELS.index(f"B-{mention.canonical_type}")
                for index in range(mention.token_start + 1, mention.token_end):
                    row[index] = LABELS.index(f"I-{mention.canonical_type}")
            features.extend(matrices)
            targets.extend(labels)
        if not features or not sum(len(row) for row in targets):
            raise EntityRecognitionError("training partition contains no tokens")
        x = torch.cat(features)
        y = torch.tensor([label for row in targets for label in row], dtype=torch.long)
        weights = torch.zeros((dimension, len(LABELS)), dtype=torch.float64, requires_grad=True)
        bias = torch.zeros(len(LABELS), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weights, bias], max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(x @ weights + bias, y) + 0.0001 * weights.square().sum()
            if not torch.isfinite(loss):
                raise EntityRecognitionError("BIO training loss is not finite")
            loss.backward()
            return loss

        optimizer.step(closure)
        return cls(encoder, weights, bias)

    def predict(self, documents: Iterable[RawDocument]) -> tuple[EntityPrediction, ...]:
        predictions = []
        for document in documents:
            if not isinstance(document, RawDocument):
                raise TypeError("prediction requires RawDocument instances")
            matrices, _ = _features(self.encoder, document, self.weights.shape[0])
            for sentence, matrix in zip(document.sentences, matrices):
                if not len(sentence.tokens):
                    continue
                probabilities = torch.softmax(matrix @ self.weights + self.bias, dim=1)
                indices = probabilities.argmax(dim=1).tolist()
                start, kind = None, None

                def emit(end):
                    if start is not None:
                        predictions.append(EntityPrediction(
                            document.document_id, Span(sentence.tokens[start].span.start, sentence.tokens[end - 1].span.end),
                            kind, sentence.sentence_index, METHOD, MODEL_VERSION, None))

                for index, label_index in enumerate(indices):
                    label = LABELS[label_index]
                    prefix, current = (label.split("-", 1) if label != "O" else ("O", None))
                    if prefix != "I" or current != kind:
                        emit(index)
                        start, kind = (index, current) if current else (None, None)
                emit(len(indices))
        return tuple(sorted(predictions, key=lambda item: (item.document_id, item.span.start, item.span.end)))
