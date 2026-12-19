"""BERT sentence encoder (all-MiniLM-L6-v2, a distilled Sentence-BERT model).

Runs through ONNX Runtime so it needs no GPU and no PyTorch at inference time.
The model files live in models/minilm/ (see scripts/download_models.py).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import settings


class SentenceEncoder:
    def __init__(self, model_dir: Path | str | None = None, max_len: int = 256):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir or settings.minilm_dir)
        if not (model_dir / "model.onnx").exists():
            raise FileNotFoundError(
                f"MiniLM model not found in {model_dir}. Run: python scripts/download_models.py")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = settings.onnx_threads
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalised 384-d embeddings (mean pooling, as in Sentence-BERT)."""
        out = np.zeros((len(texts), 384), np.float32)
        todo = [i for i, t in enumerate(texts) if t not in self._cache]
        for s in range(0, len(todo), batch_size):
            idx = todo[s:s + batch_size]
            enc = self.tok.encode_batch([texts[i] or "." for i in idx])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                             "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            emb = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            for i, e in zip(idx, emb):
                self._cache[texts[i]] = e
        for i, t in enumerate(texts):
            out[i] = self._cache[t]
        if len(self._cache) > 50000:
            self._cache.clear()
        return out

    def similarity(self, a: str, b: str) -> float:
        ea, eb = self.encode([a, b])
        return float(ea @ eb)


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?;])\s+|\n+", text) if len(p.strip()) > 2]
    return parts or [text.strip() or "."]


@lru_cache(maxsize=1)
def get_encoder() -> SentenceEncoder:
    return SentenceEncoder()
