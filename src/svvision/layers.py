"""Drop-in replacements for ``nn.Linear`` and ``nn.MultiheadAttention``.

Spectral shift (SVDiff, Han et al. 2023, Sec. 3.2): decompose a frozen weight
``W = U diag(sigma) V^T`` once, then train only a shift ``delta`` of the
singular values, so the adapted weight is ``U diag(ReLU(sigma + s * delta)) V^T``.
``s`` is an inference-time scale (SVDiff Appendix E.3) and is 1 during training.

LoRA (Hu et al. 2021) is included as the baseline: ``W = W0 + (alpha / r) B A``.

Every wrapper equals the layer it wraps at initialisation (``delta = 0``,
``B = 0``), so wrapping a pretrained model does not change its outputs.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECTIONS = ("q", "k", "v", "o")


def _svd(weight: torch.Tensor, top_k: int | None):
    U, S, Vh = torch.linalg.svd(weight.float(), full_matrices=False)
    if top_k is not None:
        U, S, Vh = U[:, :top_k], S[:top_k], Vh[:top_k, :]
    return U, S, Vh


def _frozen_copy(t: torch.Tensor | None) -> nn.Parameter | None:
    return None if t is None else nn.Parameter(t.detach().clone(), requires_grad=False)


class SpectralShiftLinear(nn.Module):
    """``nn.Linear`` whose only trainable parameters are singular-value shifts."""

    def __init__(self, linear: nn.Linear, top_k: int | None = None):
        super().__init__()
        U, S, Vh = _svd(linear.weight.data, top_k)
        self.register_buffer("U", U)
        self.register_buffer("S", S)
        self.register_buffer("Vh", Vh)
        self.delta = nn.Parameter(torch.zeros_like(S))
        self.bias = _frozen_copy(linear.bias)
        self.scale = 1.0

    def get_weight(self, dtype: torch.dtype) -> torch.Tensor:
        S_shifted = F.relu(self.S + self.scale * self.delta).to(dtype)
        return (self.U.to(dtype) * S_shifted) @ self.Vh.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.get_weight(x.dtype), self.bias)


class _WrappedMHA(nn.Module):
    """Shared forward for attention wrappers that rebuild Q, K, V and out weights."""

    def _init_common(self, mha: nn.MultiheadAttention) -> None:
        if not mha._qkv_same_embed_dim:
            raise ValueError("Only MultiheadAttention with a packed in_proj_weight is supported.")
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.dropout = mha.dropout
        self.batch_first = mha.batch_first
        self.in_proj_bias = _frozen_copy(mha.in_proj_bias)
        self.out_proj_bias = _frozen_copy(mha.out_proj.bias)

    @staticmethod
    def _split(mha: nn.MultiheadAttention):
        wq, wk, wv = mha.in_proj_weight.data.chunk(3, dim=0)
        return zip(_PROJECTIONS, (wq, wk, wv, mha.out_proj.weight.data))

    def _reconstruct(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False,
                attn_mask=None, **kwargs):
        if self.batch_first:
            query, key, value = (t.transpose(0, 1) for t in (query, key, value))
        dtype = query.dtype
        in_proj_w = torch.cat([self._reconstruct(n, dtype) for n in ("q", "k", "v")], dim=0)
        attn_out, attn_weights = F.multi_head_attention_forward(
            query, key, value,
            self.embed_dim, self.num_heads,
            in_proj_w, self.in_proj_bias,
            None, None, False,
            self.dropout, self._reconstruct("o", dtype), self.out_proj_bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
        )
        if self.batch_first:
            attn_out = attn_out.transpose(0, 1)
        return attn_out, attn_weights


class SpectralShiftMHA(_WrappedMHA):
    """``nn.MultiheadAttention`` with a separate spectral shift on Q, K, V and out."""

    def __init__(self, mha: nn.MultiheadAttention, top_k: int | None = None):
        super().__init__()
        self._init_common(mha)
        self.scale = 1.0
        for name, W in self._split(mha):
            U, S, Vh = _svd(W, top_k)
            self.register_buffer(f"U_{name}", U)
            self.register_buffer(f"S_{name}", S)
            self.register_buffer(f"Vh_{name}", Vh)
            setattr(self, f"delta_{name}", nn.Parameter(torch.zeros_like(S)))

    def _reconstruct(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        U = getattr(self, f"U_{name}").to(dtype)
        S = getattr(self, f"S_{name}")
        Vh = getattr(self, f"Vh_{name}").to(dtype)
        delta = getattr(self, f"delta_{name}")
        return (U * F.relu(S + self.scale * delta).to(dtype)) @ Vh


class LoRALinear(nn.Module):
    """``nn.Linear`` with a frozen weight plus a trainable low-rank update."""

    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        out_features, in_features = linear.weight.shape
        self.register_buffer("W0", linear.weight.data.clone())
        self.bias = _frozen_copy(linear.bias)
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        W = self.W0.to(dtype) + self.scaling * (self.lora_B.to(dtype) @ self.lora_A.to(dtype))
        return F.linear(x, W, self.bias)


class LoRAMHA(_WrappedMHA):
    """``nn.MultiheadAttention`` with LoRA on Q, K, V and out."""

    def __init__(self, mha: nn.MultiheadAttention, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self._init_common(mha)
        self.scaling = alpha / rank
        for name, W in self._split(mha):
            out_f, in_f = W.shape
            self.register_buffer(f"W0_{name}", W.clone())
            A = nn.Parameter(torch.empty(rank, in_f))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            setattr(self, f"lora_A_{name}", A)
            setattr(self, f"lora_B_{name}", nn.Parameter(torch.zeros(out_f, rank)))

    def _reconstruct(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        W0 = getattr(self, f"W0_{name}").to(dtype)
        A = getattr(self, f"lora_A_{name}").to(dtype)
        B = getattr(self, f"lora_B_{name}").to(dtype)
        return W0 + self.scaling * (B @ A)


SPECTRAL_LAYERS = (SpectralShiftLinear, SpectralShiftMHA)


def set_spectral_scale(model: nn.Module, scale: float) -> None:
    """Set the inference-time shift scale ``s`` on every spectral-shift layer."""
    for m in model.modules():
        if isinstance(m, SPECTRAL_LAYERS):
            m.scale = scale
