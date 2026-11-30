"""Experimental decoding of a saved semi-Markov model."""
import math
from dataclasses import dataclass
from numbers import Real

import torch

from project2_from_project1.src.entity_recognition import RawDocument
from project2_from_project1.src.entity_recognition.crf_features import encode_batches
from project2_from_project1.src.entity_recognition.crf_model import LABELS, METHOD, MODEL_VERSION
from project2_from_project1.src.entity_recognition.semicrf import (
    OUTSIDE, segment_marginals, valid_segment_mask, viterbi,
)
from project2_from_project1.src.supervised_contracts import EntityPrediction, Span


@dataclass(frozen=True)
class SpanCandidate:
    """A ranked mention candidate in the label schema of its source model."""

    document_id: str
    sentence_index: int
    span: Span
    canonical_type: str
    marginal_probability: float


def _encode_documents(model, documents):
    lookup, sentences = {}, []
    for document in documents:
        if not isinstance(document, RawDocument):
            raise TypeError("the semi-Markov CRF predicts RawDocument instances only")
        for sentence in document.sentences:
            lookup[(document.document_id, sentence.sentence_index)] = sentence
            sentences.append((document.document_id, document.text, sentence))
    return lookup, encode_batches(model.vocabulary, sentences, model.max_segment)


def predict_with_outside_penalty(model, documents, outside_penalty=0.0):
    """Penalize OUTSIDE in Viterbi only; marginals remain from the original model."""
    if isinstance(outside_penalty, bool) or not isinstance(outside_penalty, Real) or not math.isfinite(outside_penalty) or outside_penalty < 0:
        raise ValueError("outside_penalty must be finite and non-negative")
    lookup, batches = _encode_documents(model, documents)
    predictions = []
    with torch.no_grad():
        for batch in batches:
            scores = model.segment_scores(batch)
            arguments = (batch.lengths, model.transitions, model.start, model.end)
            marginal = segment_marginals(scores, *arguments)
            adjusted = scores.clone()
            adjusted[..., OUTSIDE] -= outside_penalty
            paths, _ = viterbi(adjusted, *arguments)
            for b, ((document_id, sentence_index), path) in enumerate(zip(batch.keys, paths)):
                tokens = lookup[(document_id, sentence_index)].tokens
                for segment in path:
                    if segment.label != OUTSIDE:
                        predictions.append(EntityPrediction(document_id,
                            Span(tokens[segment.start].span.start, tokens[segment.start + segment.size - 1].span.end),
                            LABELS[segment.label], sentence_index, METHOD, MODEL_VERSION,
                            float(marginal[b, segment.start, segment.size - 1, segment.label])))
    return tuple(sorted(predictions, key=lambda item: (item.document_id, item.span.start, item.span.end)))


@torch.no_grad()
def predict_top_k(model, documents, *, top_k: int, min_marginal: float) -> tuple[SpanCandidate, ...]:
    """Return up to K overlapping candidates per sentence, with an inclusive marginal cutoff.

    Candidates rank by decreasing probability within each sentence. Exact ties
    use start offset, then span length, then model label index. Marginals are
    uncalibrated and describe alternative segmentations of the sentence.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if isinstance(min_marginal, bool) or not isinstance(min_marginal, Real) or not 0 <= min_marginal <= 1:
        raise ValueError("min_marginal must be a number between 0 and 1")
    labels = getattr(model, "labels", LABELS)
    lookup, batches = _encode_documents(model, documents)
    candidates = []
    for batch in batches:
        marginals = segment_marginals(model.segment_scores(batch), batch.lengths,
                                     model.transitions, model.start, model.end)
        if not torch.isfinite(marginals).all():
            raise ValueError("model produced nonfinite segment marginals")
        selected = (marginals >= min_marginal) & valid_segment_mask(batch.lengths, *marginals.shape[1:])
        selected[..., OUTSIDE] = False
        for key, probabilities, keep in zip(batch.keys, marginals, selected):
            indices = keep.nonzero()
            scores = probabilities[tuple(indices.unbind(dim=1))]
            order = scores.argsort(descending=True, stable=True)[:top_k]
            tokens = lookup[key].tokens
            for (start, length_index, label), score in zip(indices[order].tolist(), scores[order].tolist()):
                candidates.append(SpanCandidate(*key,
                    Span(tokens[start].span.start, tokens[start + length_index].span.end), labels[label], score))
    return tuple(candidates)
