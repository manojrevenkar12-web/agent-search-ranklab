"""Cross-encoder: reads the question and a page together and scores whether the page states the fact asked
about. It is a relevance model only; whether the value is current is left to the ranker's other signals."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from ..index.encoder import Encoder, build, encode_pairs


class CrossEncoder(nn.Module):
    def __init__(self, enc: Encoder) -> None:
        super().__init__()
        self.enc = enc
        self.head = nn.Linear(enc.norm.normalized_shape[0], 1)

    def forward(self, ids: torch.Tensor, seg: torch.Tensor, match: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.enc(ids, seg, match)[:, 0]).squeeze(-1)
        return out


def train(cfg: dict[str, Any], tok: Tokenizer, pairs: list[tuple[str, str]], targets: list[float], seed: int) -> CrossEncoder:
    c = cfg["cross"]
    torch.manual_seed(seed)
    model = CrossEncoder(build(cfg, tok.get_vocab_size(), int(c["max_len"]), pair=True))
    opt = torch.optim.AdamW(model.parameters(), lr=float(c["lr"]), weight_decay=0.01)
    n, bs = len(pairs), int(c["batch"])
    steps = int(c["epochs"]) * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(c["lr"]), total_steps=steps, pct_start=0.1)
    y = torch.tensor(targets, dtype=torch.float32)
    model.train()
    for epoch in range(int(c["epochs"])):
        order = np.random.default_rng(seed * 100 + epoch).permutation(n)
        for s in range(n // bs):
            idx = order[s * bs : (s + 1) * bs]
            ids, seg, match = encode_pairs(tok, [pairs[i][0] for i in idx], [pairs[i][1] for i in idx], int(c["max_len"]))
            loss = F.binary_cross_entropy_with_logits(model(ids, seg, match), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if s % 100 == 0:
                print(f"cross-encoder epoch {epoch} step {s}/{n // bs} loss {float(loss):.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def score(model: nn.Module, tok: Tokenizer, query: str, docs: list[str], max_len: int, batch: int = 128) -> np.ndarray:
    out = []
    for i in range(0, len(docs), batch):
        chunk = docs[i : i + batch]
        out.append(model(*encode_pairs(tok, [query] * len(chunk), chunk, max_len)).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
