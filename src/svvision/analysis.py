"""Things spectral shifts allow that the other methods do not: scaling and merging."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from svvision.engine import evaluate_accuracy
from svvision.layers import set_spectral_scale


def evaluate_spectral_scaling(
    model: nn.Module,
    testloader: DataLoader,
    scales=(0.0, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0),
    log=print,
) -> dict[float, float]:
    """Accuracy when every shift is scaled by ``s`` at inference (SVDiff Appendix E.3).

    ``Sigma' = diag(ReLU(sigma + s * delta))``. No retraining. Scale is reset to 1.
    """
    results = {}
    try:
        for s in scales:
            set_spectral_scale(model, s)
            acc = evaluate_accuracy(model, testloader)
            results[s] = round(acc, 2)
            log(f"Inference scale s={s:.2f} -> Top-1 Acc: {acc:.2f}%")
    finally:
        set_spectral_scale(model, 1.0)
    return results


def merge_spectral_shifts(model_a: nn.Module, model_b: nn.Module,
                          alpha: float | None = None) -> nn.Module:
    """Combine two models' shifts (SVDiff Eq. 4 and 5). Returns a new model.

    ``alpha=None``: ``Sigma' = diag(ReLU(sigma + delta_A + delta_B))``
    ``alpha`` in [0, 1]: ``Sigma' = diag(ReLU(sigma + alpha delta_A + (1 - alpha) delta_B))``

    Everything else, including the head, is copied from ``model_a``.
    """
    if alpha is not None and not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be None or in [0, 1], got {alpha}")
    merged = copy.deepcopy(model_a)
    state_a, state_b = model_a.state_dict(), model_b.state_dict()
    merged_state = merged.state_dict()
    delta_keys = [k for k in merged_state if k.rsplit(".", 1)[-1].startswith("delta")]
    if not delta_keys:
        raise ValueError("model_a has no spectral-shift parameters to merge.")
    for k in delta_keys:
        if alpha is None:
            merged_state[k] = state_a[k] + state_b[k]
        else:
            merged_state[k] = alpha * state_a[k] + (1.0 - alpha) * state_b[k]
    merged.load_state_dict(merged_state)
    return merged


@torch.no_grad()
def splice_head_rows(target: nn.Module, source: nn.Module, rows: slice) -> None:
    """Copy ``source``'s classifier rows into ``target`` (e.g. classes 50-99 of Split-B)."""
    target.heads.head.weight[rows] = source.heads.head.weight[rows]
    target.heads.head.bias[rows] = source.heads.head.bias[rows]
