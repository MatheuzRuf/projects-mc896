"""Encoder alignment across window boundaries using a fake external model."""
import sys
from types import SimpleNamespace

import numpy as np
import torch

from project2_from_project1.src.entity_recognition.corpus import RawDocument


def test_local_encoder_averages_subwords_and_keeps_tokens_across_windows(monkeypatch, tmp_path):
    class Encoding(dict):
        def word_ids(self):
            return [0, 0, 2, 3]

    class Tokenizer:
        is_fast = True
        unk_token_id = 99
        pad_token_id = 0
        def __call__(self, words, **kwargs):
            return Encoding(input_ids=[2, 4, 8, 16])
        def num_special_tokens_to_add(self, pair=False):
            return 2
        def build_inputs_with_special_tokens(self, ids):
            return [101, *ids, 102]

    class Model:
        config = SimpleNamespace(max_position_embeddings=5)
        def eval(self):
            return self
        def parameters(self):
            return iter(())
        def __call__(self, input_ids, attention_mask):
            assert input_ids.shape == (2, 5)
            assert attention_mask.tolist() == [[True] * 5, [True] * 4 + [False]]
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1).float())

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert kwargs["local_files_only"] is True
            return Tokenizer()

    class AutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert kwargs["local_files_only"] is True
            return Model()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=AutoTokenizer, AutoModel=AutoModel))
    from project3.src.biomedbert_encoder import BiomedBertEncoder
    encoder = BiomedBertEncoder(tmp_path)
    assert encoder.model_id == "local-checkpoint-unverified"
    assert encoder.identity["verified"] is False
    features, = encoder.encode(RawDocument("doc", "Alpha beta gamma delta"))
    np.testing.assert_array_equal(features[:, 0], [3, 99, 8, 16])


def test_checkpoint_identity_requires_official_files_and_no_overriding_assets():
    from project3.src.biomedbert_encoder import MODEL_ID, OFFICIAL_HASHES, REVISION, checkpoint_identity

    identity = checkpoint_identity(dict(OFFICIAL_HASHES))
    assert identity["model_id"] == MODEL_ID
    assert identity["verified"] is True
    assert identity["revision"] == REVISION
    assert checkpoint_identity({**OFFICIAL_HASHES, "tokenizer.json": "other"})["verified"] is False
    assert checkpoint_identity({**OFFICIAL_HASHES, "vocab.txt": "changed"})["verified"] is False
