"""Independent multi-label span classification for incomplete pseudoannotations."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from project2_from_project1.src.entity_recognition.corpus import RawDocument


@dataclass(frozen=True)
class Example:
    sentence: int
    first: int
    last: int
    start: int
    end: int
    labels: tuple


def intersects(a, b):
    return a[0] < b[1] and b[0] < a[1]


def make_examples(record, types, max_width):
    """Enumerate sentence-local spans; -1 means unknown, not negative."""
    doc = RawDocument(record['case_id'], record['text'])
    positives = defaultdict(set)
    for mention in record['mentions']:
        positives[(mention['start'], mention['end'])].add(mention['type'])
    uncertain = [tuple(offset) for item in record['unresolved_mentions']
                 for offset in item['offset_candidates']]
    examples, proposed = [], set()
    for sentence in doc.sentences:
        tokens = sentence.tokens
        for first in range(len(tokens)):
            for last in range(first, min(len(tokens), first + max_width)):
                start, end = tokens[first].span.start, tokens[last].span.end
                target = positives.get((start, end), set())
                if target:
                    labels = tuple(1 if kind in target else -1 for kind in types)
                elif any(intersects((start, end), offset) for offset in [*positives, *uncertain]):
                    labels = (-1,) * len(types)
                else:
                    labels = (0,) * len(types)
                examples.append(Example(sentence.sentence_index, first, last, start, end, labels))
                proposed.add((start, end))
    return examples, proposed


def max_train_width(records):
    """Largest aligned training mention, plus count not expressible by tokenizer."""
    width, aligned, total = 1, 0, 0
    for record in records:
        gold = {(m['start'], m['end']) for m in record['mentions']}
        total += len(gold)
        for sentence in RawDocument(record['case_id'], record['text']).sentences:
            starts = {t.span.start: i for i, t in enumerate(sentence.tokens)}
            ends = {t.span.end: i for i, t in enumerate(sentence.tokens)}
            for start, end in gold:
                if start in starts and end in ends and starts[start] <= ends[end]:
                    width = max(width, ends[end] - starts[start] + 1)
                    aligned += 1
    return width, total - aligned


def span_features(vectors, examples):
    if not examples:
        return np.empty((0, 0), dtype=np.float32)
    features = []
    for x in examples:
        row = vectors[x.sentence]
        features.append(np.concatenate((row[x.first], row[x.last], row[x.first:x.last + 1].mean(axis=0))))
    return np.asarray(features, dtype=np.float32)


def train_examples(examples, negative_ratio, rng):
    positive = [x for x in examples if 1 in x.labels]
    negatives = [x for x in examples if 0 in x.labels]
    rng.shuffle(negatives)
    return positive + negatives[:max(1, len(positive)) * negative_ratio]


def metric(records, predictions, proposals):
    gold, predicted, overlapping = set(), set(), set()
    proposal_gold = 0
    for record, pred, offsets in zip(records, predictions, proposals, strict=True):
        rid = record['case_id']
        items = {(m['start'], m['end'], m['type']) for m in record['mentions']}
        gold.update((rid, *x) for x in items)
        predicted.update((rid, *x) for x in pred)
        proposal_gold += sum((start, end) in offsets for start, end, _ in items)
        for item in items:
            if any(item != other and intersects(item[:2], other[:2]) for other in items):
                overlapping.add((rid, *item))
    tp = len(gold & predicted)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    return {'gold': len(gold), 'predicted': len(predicted), 'true_positive': tp,
            'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'proposal_recall': proposal_gold / len(gold) if gold else 0.0,
            'overlapping_gold': len(overlapping),
            'overlapping_recall': len(overlapping & predicted) / len(overlapping) if overlapping else 0.0}


def predict_from_scores(examples, probabilities, types, threshold):
    return {(x.start, x.end, kind) for x, row in zip(examples, probabilities, strict=True)
            for kind, score in zip(types, row, strict=True) if score >= threshold}


class SpanClassifier(torch.nn.Module):
    def __init__(self, feature_size, num_types):
        super().__init__()
        self.linear = torch.nn.Linear(feature_size, num_types)

    def forward(self, features):
        return self.linear(features)


def fit_head(model, features, labels, *, epochs, learning_rate, negative_weight, seed, batch_size=256):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for indexes in torch.randperm(len(features), generator=generator).split(batch_size):
            logits = model(features[indexes])
            targets = labels[indexes]
            valid = targets >= 0
            weights = torch.where(targets == 0, negative_weight, 1.0) * valid
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.clamp(min=0), reduction='none')
            loss = (loss * weights).sum() / weights.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
