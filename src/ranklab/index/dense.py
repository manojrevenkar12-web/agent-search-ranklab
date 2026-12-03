"""Bi-encoder: trained from scratch on (question, paragraph) pairs with in-batch and BM25 hard negatives."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from .encoder import Encoder, build, encode_batch


class BiEncoder(nn.Module):
    def __init__(self, enc: Encoder) -> None:
        super().__init__()
        self.enc = enc

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.enc(ids)
        m = (ids != 0).float()[..., None]
        return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)


def train(cfg: dict[str, Any], tok: Tokenizer, queries: list[str], positives: list[str], hard: list[str], seed: int) -> BiEncoder:
    c = cfg["dense"]
    torch.manual_seed(seed)
    model = BiEncoder(build(cfg, tok.get_vocab_size(), max(int(c["query_len"]), int(c["doc_len"]))))
    opt = torch.optim.AdamW(model.parameters(), lr=float(c["lr"]), weight_decay=0.01)
    n, bs, temp = len(queries), int(c["batch"]), float(c["temperature"])
    steps = int(c["epochs"]) * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(c["lr"]), total_steps=steps, pct_start=0.1)
    model.train()
    step = 0
    for epoch in range(int(c["epochs"])):
        order = np.random.default_rng(seed * 100 + epoch).permutation(n)
        for s in range(n // bs):
            idx = order[s * bs : (s + 1) * bs]
            q = model.embed(encode_batch(tok, [queries[i] for i in idx], int(c["query_len"])))
            d = model.embed(encode_batch(tok, [positives[i] for i in idx] + [hard[i] for i in idx], int(c["doc_len"])))
            loss = F.cross_entropy(q @ d.T / temp, torch.arange(len(idx)))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
    model.eval()
    return model


@torch.no_grad()
def embed_texts(model: BiEncoder, tok: Tokenizer, texts: list[str], max_len: int, batch: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        out.append(model.embed(encode_batch(tok, texts[i : i + batch], max_len)).numpy())
    return np.concatenate(out).astype(np.float32)
