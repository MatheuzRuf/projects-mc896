"""Predict sentence-local overlapping spans from case_id/text JSONL using a saved model.

Output contains case IDs, character offsets and entity types, and is private.
Example: python -m project3.scripts.predict_overlap_spans --model RUN/model.pt --input INPUT.jsonl --output NEW.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from project2_from_project1.src.entity_recognition.corpus import RawDocument
from project3.scripts.train_overlap_spans import HashEncoder, SyntheticEncoder
from project3.src.biomedbert_encoder import BiomedBertEncoder, checkpoint_hashes
from project3.src.overlap_spans import SpanClassifier, make_examples, predict_from_scores, span_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True, help='New file, never overwritten')
    parser.add_argument('--checkpoint', help='Required for a BiomedBERT-backed model')
    args = parser.parse_args()
    saved = torch.load(args.model, map_location='cpu', weights_only=True)
    config = saved['config']
    identity = config['encoder_identity']['model_id']
    if identity == 'hashed-char-ngrams-v1':
        encoder = HashEncoder()
    elif identity == 'synthetic-test-only':
        encoder = SyntheticEncoder()
    else:
        if not args.checkpoint:
            parser.error('--checkpoint is required for BiomedBERT-backed models')
        encoder = BiomedBertEncoder(args.checkpoint)
        if encoder.identity != config['encoder_identity'] or checkpoint_hashes(args.checkpoint) != config['encoder_file_sha256']:
            raise ValueError('encoder identity differs from saved model')
    model = SpanClassifier(config['feature_size'], len(config['types']))
    model.load_state_dict(saved['state_dict'])
    model.eval()
    with Path(args.input).open(encoding='utf-8') as source, Path(args.output).open('x', encoding='utf-8') as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            clean = {'case_id': record['case_id'], 'text': record['text'], 'mentions': [], 'unresolved_mentions': []}
            examples, _ = make_examples(clean, config['types'], config['max_width_tokens'])
            vectors = encoder.encode(RawDocument(clean['case_id'], clean['text']))
            chunks = []
            with torch.no_grad():
                for i in range(0, len(examples), 1024):
                    features = torch.from_numpy(span_features(vectors, examples[i:i + 1024]))
                    chunks.append(torch.sigmoid(model(features)).numpy())
            scores = np.concatenate(chunks) if chunks else np.empty((0, len(config['types'])))
            for start, end, kind in sorted(predict_from_scores(examples, scores, config['types'], config['threshold'])):
                target.write(json.dumps({'case_id': clean['case_id'], 'start': start, 'end': end, 'type': kind}) + '\n')


if __name__ == '__main__':
    main()
