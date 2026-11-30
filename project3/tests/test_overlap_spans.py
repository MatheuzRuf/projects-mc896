from project3.src.overlap_spans import make_examples


def test_overlapping_positive_types_and_ambiguous_candidates_are_not_negatives():
    record = {"case_id": "x", "text": "alpha beta gamma. delta epsilon", "mentions": [
        {"start": 0, "end": 10, "type": "A"}, {"start": 6, "end": 16, "type": "B"},
        {"start": 0, "end": 10, "type": "B"}],
        "unresolved_mentions": [{"offset_candidates": [[24, 31]]}]}
    examples, _ = make_examples(record, ["A", "B"], 3)
    by_offset = {(x.start, x.end): x for x in examples}
    assert by_offset[0, 10].labels == (1, 1)
    assert by_offset[6, 16].labels == (-1, 1)
    assert by_offset[11, 16].labels == (-1, -1)
    assert by_offset[18, 23].labels == (0, 0)
    assert by_offset[24, 31].labels == (-1, -1)


def test_training_cli_smoke_only_reads_train_and_validation(tmp_path):
    import hashlib
    import json
    import subprocess
    import sys
    dataset = tmp_path / 'data'
    dataset.mkdir()
    hashes = {}
    for name, case, article in [('train', 'one', 'article1'), ('validation', 'two', 'article2')]:
        text = 'alpha beta gamma delta.'
        record = {'case_id': case, 'article_id': article, 'text': text,
                  'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                  'mentions': [{'start': 0, 'end': 10, 'type': 'A'},
                               {'start': 6, 'end': 16, 'type': 'B'}],
                  'unresolved_mentions': []}
        content = (json.dumps(record) + '\n').encode()
        (dataset / (name + '.jsonl')).write_bytes(content)
        hashes[name + '.jsonl'] = hashlib.sha256(content).hexdigest()
    (dataset / 'manifest.json').write_text(json.dumps({'files_sha256': hashes}), encoding='utf8')
    output = tmp_path / 'model'
    result = subprocess.run([sys.executable, '-m', 'project3.scripts.train_overlap_spans',
                             '--dataset-dir', str(dataset), '--output-dir', str(output),
                             '--epochs', '1'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metrics = json.loads((output / 'metrics.json').read_text(encoding='utf8'))
    assert metrics['test_evaluated'] is False
    assert metrics['validation']['proposal_recall'] == 1
    assert metrics['validation']['overlapping_gold'] == 2
    assert (output / 'model.pt').exists()
    assert (output / 'validation_predictions.jsonl').exists()
    predicted = tmp_path / 'predictions.jsonl'
    result = subprocess.run([sys.executable, '-m', 'project3.scripts.predict_overlap_spans',
                             '--model', str(output / 'model.pt'), '--input', str(dataset / 'validation.jsonl'),
                             '--output', str(predicted)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert predicted.read_text(encoding='utf8') == (output / 'validation_predictions.jsonl').read_text(encoding='utf8')
