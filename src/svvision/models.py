"""Build a ViT and adapt it with one of the fine-tuning methods compared here."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ViT_B_16_Weights, vit_b_16
from torchvision.models.vision_transformer import VisionTransformer

from svvision.layers import LoRALinear, LoRAMHA, SpectralShiftLinear, SpectralShiftMHA

METHODS = ("linear_probe", "full_ft", "lora", "svvision")
SUBSETS = ("all", "attn", "mlp")


def adapt_vit(
    model: VisionTransformer,
    method: str = "svvision",
    num_classes: int = 100,
    subset: str = "all",
    top_k: int | None = None,
    lora_rank: int = 8,
) -> VisionTransformer:
    """Freeze and wrap a torchvision ViT in place, and give it a fresh head.

    method:
      ``linear_probe``  freeze the backbone, train only the head
      ``full_ft``       train every parameter
      ``lora``          LoRA (alpha = 2 * rank) on the layers chosen by ``subset``
      ``svvision``      spectral shift on the layers chosen by ``subset``
    subset: ``all``, ``attn`` (Q, K, V, out) or ``mlp`` (both MLP linears).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")

    if method != "full_ft":
        for p in model.parameters():
            p.requires_grad = False

    if method in ("svvision", "lora"):
        if method == "svvision":
            wrap_attn = lambda m: SpectralShiftMHA(m, top_k=top_k)  # noqa: E731
            wrap_lin = lambda m: SpectralShiftLinear(m, top_k=top_k)  # noqa: E731
        else:
            wrap_attn = lambda m: LoRAMHA(m, rank=lora_rank, alpha=2 * lora_rank)  # noqa: E731
            wrap_lin = lambda m: LoRALinear(m, rank=lora_rank, alpha=2 * lora_rank)  # noqa: E731
        for block in model.encoder.layers:
            if subset in ("all", "attn"):
                block.self_attention = wrap_attn(block.self_attention)
            if subset in ("all", "mlp"):
                block.mlp[0] = wrap_lin(block.mlp[0])
                block.mlp[3] = wrap_lin(block.mlp[3])

    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def build_vit_model(
    method: str = "svvision",
    num_classes: int = 100,
    subset: str = "all",
    top_k: int | None = None,
    lora_rank: int = 8,
    pretrained: bool = True,
) -> VisionTransformer:
    """ViT-B/16 (ImageNet-1k weights unless ``pretrained=False``), adapted by ``adapt_vit``."""
    weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    return adapt_vit(vit_b_16(weights=weights), method, num_classes, subset, top_k, lora_rank)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Trainable parameters, split into backbone and head, plus the model total."""
    total = sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for p in model.heads.head.parameters())
    return {
        "total": total,
        "trainable": trainable,
        "head": head,
        "backbone_trainable": trainable - head,
    }
