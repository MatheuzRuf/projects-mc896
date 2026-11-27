"""Local frozen BiomedBERT features aligned to canonical tokens."""
from __future__ import annotations

from pathlib import Path
from collections import OrderedDict
import hashlib

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from project2_from_project1.src.entity_recognition.corpus import EntityRecognitionError, RawDocument
from project2_from_project1.src.run_manifest import sha256_file

MODEL_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
REVISION = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
OFFICIAL_HASHES = {
    "config.json": "56bab767c02bc792897638feb8addc06d483d9c73769a5f554bbabea1f5507a1",
    "tokenizer_config.json": "53b6f42b8b8daddbdc6d3532c324187a92b46c1602bd6e8d4ad5a413b4fc90e1",
    "vocab.txt": "79489a52be45e6fa033521e8ce8e4f62aedc0a742ee2aa6fc04667e5b0b1454d",
    "pytorch_model.bin": "ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193",
}


def checkpoint_hashes(checkpoint: str | Path) -> dict[str, str]:
    root = Path(checkpoint)
    return {path.relative_to(root).as_posix(): sha256_file(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def checkpoint_identity(hashes: dict[str, str]) -> dict:
    # Additional tokenizer/model files can override the four verified files.
    allowed_extras = {"source-revision.txt", "LICENSE.md", "README.md"}
    extras = set(hashes) - set(OFFICIAL_HASHES) - allowed_extras
    extras = {name for name in extras if not name.startswith(".cache/huggingface/")}
    verified = (all(hashes.get(name) == digest for name, digest in OFFICIAL_HASHES.items())
                and not extras)
    return {"model_id": MODEL_ID if verified else "local-checkpoint-unverified",
            "verified": verified, "revision": REVISION if verified else None,
            "reference_model_id": MODEL_ID}


class BiomedBertEncoder:
    """Average subword embeddings per token, using non-overlapping token windows."""

    def __init__(self, checkpoint: str | Path):
        from transformers import AutoModel, AutoTokenizer

        if not Path(checkpoint).is_dir():
            raise EntityRecognitionError("checkpoint must be a local directory")
        self.identity = checkpoint_identity(checkpoint_hashes(checkpoint))
        self.model_id = self.identity["model_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast:
            raise EntityRecognitionError("BiomedBERT requires a fast tokenizer for word alignment")
        self.model = AutoModel.from_pretrained(str(checkpoint), local_files_only=True).eval()
        self._cache = OrderedDict()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.capacity = self.model.config.max_position_embeddings - self.tokenizer.num_special_tokens_to_add(pair=False)
        if self.capacity < 1 or self.tokenizer.num_special_tokens_to_add(pair=False) != 2:
            raise EntityRecognitionError("unsupported BiomedBERT special-token layout")

    def _encode_batch(self, windows, vectors_by_sentence):
        lengths = torch.tensor([len(ids) for _, ids, _ in windows])
        tokens = pad_sequence([torch.tensor(ids) for _, ids, _ in windows], batch_first=True,
                              padding_value=self.tokenizer.pad_token_id)
        mask = torch.arange(tokens.shape[1])[None, :] < lengths[:, None]
        with torch.inference_mode():
            batch = self.model(input_ids=tokens, attention_mask=mask).last_hidden_state
        for (sentence_index, _, group_lengths), states in zip(windows, batch, strict=True):
            cursor = 1
            for size in group_lengths:
                vectors_by_sentence[sentence_index].append(states[cursor:cursor + size].mean(dim=0).cpu().numpy())
                cursor += size

    def encode(self, document: RawDocument) -> tuple[np.ndarray, ...]:
        if not isinstance(document, RawDocument):
            raise TypeError("encoder requires a RawDocument")
        key = (document.document_id, hashlib.sha256(document.text.encode("utf-8")).digest())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        sentences = document.sentences
        vectors_by_sentence = [[] for _ in sentences]
        windows = []
        for sentence_index, sentence in enumerate(sentences):
            words = [document.text[token.span.start:token.span.end] for token in sentence.tokens]
            if not words:
                continue
            encoded = self.tokenizer(words, is_split_into_words=True, add_special_tokens=False, truncation=False)
            ids, word_ids = encoded["input_ids"], encoded.word_ids()
            groups = [[] for _ in words]
            for token_id, word_id in zip(ids, word_ids, strict=True):
                if word_id is None or not 0 <= word_id < len(groups):
                    raise EntityRecognitionError("tokenizer returned invalid word alignment")
                groups[word_id].append(token_id)
            if any(not group for group in groups):
                if self.tokenizer.unk_token_id is None:
                    raise EntityRecognitionError("tokenizer omitted a token and has no UNK representation")
                groups = [group or [self.tokenizer.unk_token_id] for group in groups]
            if any(len(group) > self.capacity for group in groups):
                raise EntityRecognitionError("canonical token exceeds the encoder window")
            start = 0
            while start < len(groups):
                end, size = start, 0
                while end < len(groups) and size + len(groups[end]) <= self.capacity:
                    size += len(groups[end])
                    end += 1
                group_lengths = [len(group) for group in groups[start:end]]
                flattened = [piece for group in groups[start:end] for piece in group]
                ids = self.tokenizer.build_inputs_with_special_tokens(flattened)
                windows.append((sentence_index, ids, group_lengths))
                if len(windows) == 16:
                    self._encode_batch(windows, vectors_by_sentence)
                    windows.clear()
                start = end
        if windows:
            self._encode_batch(windows, vectors_by_sentence)
        value = tuple(np.stack(vectors) if vectors else np.empty((0, self.model.config.hidden_size), dtype=np.float32)
                      for vectors in vectors_by_sentence)
        for matrix in value:
            matrix.setflags(write=False)
        self._cache[key] = value
        if len(self._cache) > 64:
            self._cache.popitem(last=False)
        return value
