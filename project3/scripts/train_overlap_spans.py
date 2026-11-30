"""Train a frozen-encoder overlapping span classifier on private JSONL partitions.

Example: python -m project3.scripts.train_overlap_spans --dataset-dir DATA --output-dir NEW_DIR
Pseudoannotations are incomplete: absence is unknown, and disjoint candidates are weak negatives.
The reserved test split is never opened by this command. Outputs and the checkpoint are private.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from project2_from_project1.src.entity_recognition.corpus import RawDocument
from project3.src.biomedbert_encoder import BiomedBertEncoder, checkpoint_hashes
from project3.src.overlap_spans import (SpanClassifier, fit_head, make_examples, max_train_width,
                                        metric, predict_from_scores, span_features, train_examples)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_partition(root, name, expected):
    path = root / (name + '.jsonl')
    if sha(path) != expected:
        raise ValueError(f'{name} file hash does not match dataset manifest')
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records or len({r['case_id'] for r in records}) != len(records):
        raise ValueError(f'{name} is empty or has duplicate case IDs')
    for row in records:
        if hashlib.sha256(row['text'].encode('utf-8')).hexdigest() != row['text_sha256']:
            raise ValueError(f'{name} contains a text hash mismatch')
    return records


class HashEncoder:
    """Deterministic local lexical character n-gram vectors; no fitted vocabulary."""
    identity = {'model_id': 'hashed-char-ngrams-v1', 'verified': True, 'dimensions': 128}

    def encode(self, doc):
        result = []
        for sentence in doc.sentences:
            matrix = np.zeros((len(sentence.tokens), 128), dtype=np.float32)
            for i, token in enumerate(sentence.tokens):
                word = '<' + doc.text[token.span.start:token.span.end].casefold() + '>'
                grams = [word] + [word[j:j + n] for n in (2, 3, 4) for j in range(len(word) - n + 1)]
                for gram in grams:
                    digest = hashlib.blake2b(gram.encode('utf-8'), digest_size=8).digest()
                    index = int.from_bytes(digest[:4], 'little') % 128
                    matrix[i, index] += 1 if digest[4] & 1 else -1
                norm = np.linalg.norm(matrix[i])
                if norm:
                    matrix[i] /= norm
            result.append(matrix)
        return tuple(result)


class SyntheticEncoder:
    """Small deterministic encoder exclusively for synthetic CLI tests."""
    identity = {'model_id': 'synthetic-test-only', 'verified': False}

    def encode(self, doc):
        return tuple(np.array([[len(doc.text[t.span.start:t.span.end]), i + 1, 1.0]
                               for i, t in enumerate(s.tokens)], dtype=np.float32).reshape(-1, 3)
                     for s in doc.sentences)


def train(args):
    if args.epochs < 1 or args.negative_ratio < 1 or not 0 < args.negative_weight < 1 or args.learning_rate <= 0:
        raise ValueError('epochs, negative ratio and learning rate must be positive; negative weight must be between 0 and 1')
    root = Path(args.dataset_dir)
    manifest_path = root / 'manifest.json'
    dataset_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    train_rows = read_partition(root, 'train', dataset_manifest['files_sha256']['train.jsonl'])
    val_rows = read_partition(root, 'validation', dataset_manifest['files_sha256']['validation.jsonl'])
    if ({r['case_id'] for r in train_rows} & {r['case_id'] for r in val_rows} or
            {r['article_id'] for r in train_rows} & {r['article_id'] for r in val_rows}):
        raise ValueError('training and validation share a case or article')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    encoder = SyntheticEncoder() if args.synthetic_encoder else (HashEncoder() if args.encoder == 'hash' else BiomedBertEncoder(args.checkpoint))
    hashes = checkpoint_hashes(args.checkpoint) if args.encoder == 'biomedbert' and not args.synthetic_encoder else {}
    types = sorted({m['type'] for row in train_rows for m in row['mentions']})
    if not types:
        raise ValueError('training partition has no annotated entity types')
    width, unaligned = max_train_width(train_rows)
    rng = random.Random(args.seed)
    feature_parts, label_parts = [], []
    for row in train_rows:
        examples, _ = make_examples(row, types, width)
        selected = train_examples(examples, args.negative_ratio, rng)
        if selected:
            vectors = encoder.encode(RawDocument(row['case_id'], row['text']))
            feature_parts.append(span_features(vectors, selected))
            label_parts.append([x.labels for x in selected])
    features = torch.from_numpy(np.concatenate(feature_parts))
    labels = torch.tensor(sum(label_parts, []), dtype=torch.float32)
    model = SpanClassifier(features.shape[1], len(types))
    fit_head(model, features, labels, epochs=args.epochs, learning_rate=args.learning_rate,
             negative_weight=args.negative_weight, seed=args.seed)
    del features, labels, feature_parts, label_parts
    val_examples, val_probabilities, proposals = [], [], []
    with torch.no_grad():
        for row in val_rows:
            examples, offsets = make_examples(row, types, width)
            vectors = encoder.encode(RawDocument(row['case_id'], row['text']))
            chunks = []
            for i in range(0, len(examples), 1024):
                x = torch.from_numpy(span_features(vectors, examples[i:i + 1024]))
                chunks.append(torch.sigmoid(model(x)).numpy())
            val_examples.append(examples)
            val_probabilities.append(np.concatenate(chunks) if chunks else np.empty((0, len(types))))
            proposals.append(offsets)
    # Fixed grid and tie-break favour the higher threshold; no test inspection.
    grid = [round(x / 20, 2) for x in range(1, 20)]
    results = []
    for threshold in grid:
        predictions = [predict_from_scores(ex, prob, types, threshold)
                       for ex, prob in zip(val_examples, val_probabilities, strict=True)]
        results.append((threshold, metric(val_rows, predictions, proposals)))
    threshold, best = max(results, key=lambda x: (x[1]['f1'], x[0]))
    predictions = [predict_from_scores(ex, prob, types, threshold)
                   for ex, prob in zip(val_examples, val_probabilities, strict=True)]
    with (output / 'validation_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for row, spans in zip(val_rows, predictions, strict=True):
            for start, end, kind in sorted(spans):
                stream.write(json.dumps({'case_id': row['case_id'], 'start': start, 'end': end, 'type': kind}) + '\n')
    config = {'types': types, 'max_width_tokens': width, 'threshold': threshold,
              'feature_size': model.linear.in_features, 'encoder_identity': encoder.identity,
              'encoder_file_sha256': hashes}
    torch.save({'state_dict': model.state_dict(), 'config': config}, output / 'model.pt')
    metadata = {'schema_version': 1, 'supervision': 'incomplete pseudoannotations; disjoint candidates are weak negatives',
                'test_evaluated': False, 'config': config, 'seed': args.seed, 'epochs': args.epochs,
                'negative_ratio': args.negative_ratio, 'negative_weight': args.negative_weight,
                'learning_rate': args.learning_rate, 'training_unaligned_offsets': unaligned,
                'validation': best, 'threshold_grid': grid,
                'dataset_manifest_sha256': sha(manifest_path),
                'input_sha256': {n: sha(root / (n + '.jsonl')) for n in ('train', 'validation')},
                'encoder_file_sha256': hashes, 'model_sha256': sha(output / 'model.pt'), 'validation_predictions_sha256': sha(output / 'validation_predictions.jsonl'),
                'code_sha256': {str(p): sha(p) for p in (Path(__file__), Path('project3/src/overlap_spans.py'),
                                                          Path('project3/src/biomedbert_encoder.py'))},
                'versions': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__}}
    (output / 'metrics.json').write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding='utf-8')
    return {'output': str(output), 'validation': best, 'threshold': threshold, 'max_width_tokens': width}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', required=True)
    parser.add_argument('--encoder', choices=('hash', 'biomedbert'), default='hash')
    parser.add_argument('--checkpoint', help='Local frozen BiomedBERT checkpoint')
    parser.add_argument('--output-dir', required=True, help='New private directory; must not exist')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--negative-ratio', type=int, default=4)
    parser.add_argument('--negative-weight', type=float, default=0.1)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--synthetic-encoder', action='store_true', help='Synthetic fixtures only; never use for real training')
    args = parser.parse_args()
    if not args.synthetic_encoder and args.encoder == 'biomedbert' and not args.checkpoint:
        parser.error('--checkpoint is required for --encoder biomedbert')
    print(json.dumps(train(args)))


if __name__ == '__main__':
    main()
