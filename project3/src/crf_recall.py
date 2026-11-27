"""Experimental decoding of a saved semi-Markov model."""
import math
from numbers import Real

import torch

from project2_from_project1.src.entity_recognition import RawDocument
from project2_from_project1.src.entity_recognition.crf_features import encode_batches
from project2_from_project1.src.entity_recognition.crf_model import LABELS, METHOD, MODEL_VERSION
from project2_from_project1.src.entity_recognition.semicrf import OUTSIDE, segment_marginals, viterbi
from project2_from_project1.src.supervised_contracts import EntityPrediction, Span


def predict_with_outside_penalty(model, documents, outside_penalty=0.0):
    """Penalize OUTSIDE in Viterbi only; marginals remain from the original model."""
    if isinstance(outside_penalty, bool) or not isinstance(outside_penalty, Real) or not math.isfinite(outside_penalty) or outside_penalty < 0:
        raise ValueError("outside_penalty must be finite and non-negative")
    lookup, sentences = {}, []
    for document in documents:
        if not isinstance(document, RawDocument):
            raise TypeError("the semi-Markov CRF predicts RawDocument instances only")
        for sentence in document.sentences:
            lookup[(document.document_id, sentence.sentence_index)] = sentence
            sentences.append((document.document_id, document.text, sentence))
    predictions = []
    with torch.no_grad():
        for batch in encode_batches(model.vocabulary, sentences, model.max_segment):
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
