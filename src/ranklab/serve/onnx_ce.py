"""The cross-encoder exported to ONNX and served with ONNX Runtime, in fp32 and with int8 dynamic quantisation."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .. import config
from ..index.encoder import encode_pairs

if TYPE_CHECKING:
    from ..lab.artifacts import Artifacts
    from ..rank.cross import CrossEncoder


class Exportable(nn.Module):
    """The trained cross-encoder's weights in a plain re-implementation of nn.TransformerEncoderLayer (pre-norm,
    ReLU) whose shapes stay symbolic in ONNX. nn.MultiheadAttention bakes the traced sequence length in."""

    def __init__(self, ce: CrossEncoder) -> None:
        super().__init__()
        self.ce = ce
        self.layers: list[Any] = list(ce.enc.body.layers)
        self.heads = int(self.layers[0].self_attn.num_heads)

    def forward(self, ids: torch.Tensor, seg: torch.Tensor, match: torch.Tensor) -> torch.Tensor:
        enc: Any = self.ce.enc
        x = enc.emb(ids) + enc.pos(torch.arange(ids.shape[1], device=ids.device))[None] + enc.seg(seg) + enc.match(match)
        bias = (ids == 0).to(x.dtype)[:, None, None, :] * -1e9
        for layer in self.layers:
            h = layer.norm1(x)
            qkv = nn.functional.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            b, t, d = q.shape
            dh = d // self.heads
            q, k, v = (z.reshape(b, t, self.heads, dh).transpose(1, 2) for z in (q, k, v))
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh) + bias, dim=-1) @ v
            x = x + layer.self_attn.out_proj(att.transpose(1, 2).reshape(b, t, d))
            x = x + layer.linear2(torch.relu(layer.linear1(layer.norm2(x))))
        out: torch.Tensor = self.ce.head(enc.norm(x)[:, 0]).squeeze(-1)
        return out


def export(a: Artifacts, d: Path) -> tuple[Path, Path]:
    fp32, int8 = d / "cross.onnx", d / "cross.int8.onnx"
    if not fp32.exists():
        m = Exportable(a.ce).eval()
        x = encode_pairs(a.tok, ["what year did the bridge open", "who built it"], ["the bridge opened in 1932 after work began", "a page"], 160)
        with torch.no_grad():
            ref, got = a.ce(*x), m(*x)
        assert torch.allclose(ref, got, atol=1e-4), (ref, got)
        axes = {n: {0: "batch", 1: "seq"} for n in ("ids", "seg", "match")}
        torch.onnx.export(m, x, str(fp32), input_names=["ids", "seg", "match"], output_names=["score"], dynamic_axes={**axes, "score": {0: "batch"}}, opset_version=17, dynamo=False)
    if not int8.exists():
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return fp32, int8


@cache
def session(int8: bool, threads: int) -> ort.InferenceSession:
    from ..lab.artifacts import _dir, get

    fp32, q8 = export(get(), _dir())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(q8 if int8 else fp32), opts, providers=["CPUExecutionProvider"])


def score(a: Artifacts, query: str, docs: list[str], int8: bool, batch: int = 64, threads: int | None = None) -> np.ndarray:
    """threads=None: the serving setting (config/serve.yml), used for every latency measurement."""
    s = session(int8, int(config.load("serve")["threads"]) if threads is None else threads)
    max_len = int(config.load("models")["cross"]["max_len"])
    out = []
    for i in range(0, len(docs), batch):
        chunk = docs[i : i + batch]
        ids, seg, match = encode_pairs(a.tok, [query] * len(chunk), chunk, max_len)
        out.append(s.run(None, {"ids": ids.numpy(), "seg": seg.numpy(), "match": match.numpy()})[0].reshape(-1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)
