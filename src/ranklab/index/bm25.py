"""BM25 over word tokens, as a sparse document-term matrix of precomputed weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .text import words


@dataclass
class BM25:
    vocab: dict[str, int]
    weights: sparse.csc_matrix  # docs x terms, BM25 term weight including idf

    @classmethod
    def build(cls, texts: list[str], k1: float, b: float) -> BM25:
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lens = np.zeros(len(texts))
        for i, t in enumerate(texts):
            ws = words(t)
            lens[i] = len(ws)
            counts: dict[int, int] = {}
            for w in ws:
                j = vocab.setdefault(w, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i)
                cols.append(j)
                vals.append(c)
        tf = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(texts), len(vocab)))
        df = np.bincount(tf.indices, minlength=len(vocab))
        idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lens / lens.mean())
        tf = tf.tocoo()
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        return cls(vocab, sparse.csr_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape).tocsc())

    def scores(self, query: str) -> np.ndarray:
        ids = [self.vocab[w] for w in words(query) if w in self.vocab]
        if not ids:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()

    def top(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(query)
        idx = np.argpartition(-s, min(k, len(s) - 1))[:k]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        return idx, s[idx]
