"""Music Transformer with relative position representations (Huang et al., 2018).

Architecture and parameter names follow the MusicTransformer of the dattri benchmark (rpr=True), itself from
https://github.com/gwinndr/MusicTransformer-Pytorch (MIT licence). Differences: GELU activation by default
(dattri: ReLU), no dropout (dattri: 0.1), batch-first layout, and no in-place operations, so that double backward
and forward-mode differentiation work.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

VOCAB_SIZE = 390  # 388 event tokens + TOKEN_END + TOKEN_PAD
SEQ_LEN = 256


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(1))  # (max_len, 1, d_model), as in dattri


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, er_len: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.Er = nn.Parameter(torch.rand(er_len, self.head_dim))
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        h, hd = self.n_heads, self.head_dim
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q * hd**-0.5
        q = q.reshape(b, l, h, hd).transpose(1, 2).reshape(b * h, l, hd)
        k = k.reshape(b, l, h, hd).transpose(1, 2).reshape(b * h, l, hd)
        v = v.reshape(b, l, h, hd).transpose(1, 2).reshape(b * h, l, hd)
        scores = torch.bmm(q, k.transpose(1, 2))
        er = self.Er[max(0, self.Er.shape[0] - l) :, :]
        qe = torch.einsum("bld,md->blm", q, er)
        scores = scores + _skew(qe)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.bmm(attn, v).reshape(b, h, l, hd).transpose(1, 2).reshape(b, l, d)
        return self.out_proj(out)


def _skew(qe: torch.Tensor) -> torch.Tensor:
    """Skewing trick of Huang et al. (2018), identical to dattri's _skew."""
    sz = qe.shape[1]
    mask = (torch.triu(torch.ones(sz, sz, device=qe.device)) == 1).to(qe.dtype).flip(0)
    qe = mask * qe
    qe = F.pad(qe, (1, 0, 0, 0, 0, 0))
    qe = torch.reshape(qe, (qe.shape[0], qe.shape[2], qe.shape[1]))
    return qe[:, 1:, :]


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, er_len: int, activation: str) -> None:
        super().__init__()
        self.self_attn = Attention(d_model, n_heads, er_len)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.act = {"relu": F.relu, "gelu": F.gelu}[activation]

    def forward(self, x: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x, causal))
        return self.norm2(x + self.linear2(self.act(self.linear1(x))))


class Encoder(nn.Module):
    def __init__(self, n_layers: int, **kw) -> None:
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(**kw) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(kw["d_model"])


class TransformerShell(nn.Module):
    """Holds the encoder under the attribute name used by nn.Transformer in dattri."""

    def __init__(self, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder


class MusicTransformer(nn.Module):
    def __init__(self, n_layers: int = 6, n_heads: int = 8, d_model: int = 512, d_ff: int = 1024,
                 max_seq: int = SEQ_LEN, activation: str = "gelu") -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq)
        self.transformer = TransformerShell(
            Encoder(n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, er_len=max_seq, activation=activation))
        self.Wout = nn.Linear(d_model, VOCAB_SIZE)
        # nn.Transformer applies xavier_uniform_ to every matrix inside it (including Er)
        for p in self.transformer.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, length) token ids. Returns the input of the output layer, (batch, length, d_model)."""
        l = x.shape[1]
        causal = torch.triu(torch.ones(l, l, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.embedding(x) + self.positional_encoding.pe[:l, 0, :]
        for layer in self.transformer.encoder.layers:
            h = layer(h, causal)
        return self.transformer.encoder.norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits (batch, length, vocab) of the next event at every position."""
        return self.Wout(self.features(x))

