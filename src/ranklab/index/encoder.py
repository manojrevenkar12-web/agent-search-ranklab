"""One small transformer shape used twice: as a bi-encoder (query and page embedded separately) and as a
cross-encoder (query and page read together)."""

from __future__ import annotations

from typing import Any

import torch
from tokenizers import Tokenizer
from torch import nn


class Encoder(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, ff: int, p: float, max_len: int, pair: bool = False) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        # for a (query, page) pair: which segment a token is in, and whether it also occurs in the other segment
        self.seg = nn.Embedding(2, d) if pair else None
        self.match = nn.Embedding(2, d) if pair else None
        layer = nn.TransformerEncoderLayer(d, heads, ff, p, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, ids: torch.Tensor, seg: torch.Tensor | None = None, match: torch.Tensor | None = None) -> torch.Tensor:
        pad = ids == 0
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))[None]
        if self.seg is not None and self.match is not None and seg is not None and match is not None:
            x = x + self.seg(seg) + self.match(match)
        return self.norm(self.body(x, src_key_padding_mask=pad))


def build(cfg: dict[str, Any], vocab: int, max_len: int, pair: bool = False) -> Encoder:
    e = cfg["encoder"]
    return Encoder(vocab, int(e["d_model"]), int(e["layers"]), int(e["heads"]), int(e["ff"]), float(e["dropout"]), max_len, pair)


SPECIAL_IDS = frozenset(range(5))


def encode_pairs(tok: Tokenizer, queries: list[str], docs: list[str], max_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token ids, segment ids, and an exact-match flag: the token also occurs in the other segment (as in DrQA).
    The flag lets a small model trained from scratch learn lexical overlap at once and spend capacity on the rest."""
    tok.enable_truncation(max_len)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    enc = tok.encode_batch(list(zip(queries, docs, strict=True)))
    tok.no_padding()
    ids = torch.tensor([e.ids for e in enc], dtype=torch.long)
    seg = torch.tensor([e.type_ids for e in enc], dtype=torch.long)
    match = torch.zeros_like(ids)
    for r, e in enumerate(enc):
        q = {i for i, t in zip(e.ids, e.type_ids, strict=True) if t == 0 and i not in SPECIAL_IDS}
        d = {i for i, t, m in zip(e.ids, e.type_ids, e.attention_mask, strict=True) if t == 1 and m and i not in SPECIAL_IDS}
        match[r] = torch.tensor([int((i in d) if t == 0 else (i in q)) if i not in SPECIAL_IDS else 0 for i, t in zip(e.ids, e.type_ids, strict=True)])
    return ids, seg, match


def encode_batch(tok: Tokenizer, texts: list[str], max_len: int, pair: list[str] | None = None) -> torch.Tensor:
    tok.enable_truncation(max_len)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    enc = tok.encode_batch(list(zip(texts, pair, strict=True)) if pair is not None else texts)
    tok.no_padding()
    return torch.tensor([e.ids for e in enc], dtype=torch.long)
