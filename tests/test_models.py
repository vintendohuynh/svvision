import copy

import pytest
import torch
from torchvision.models.vision_transformer import VisionTransformer

from svvision.analysis import merge_spectral_shifts, splice_head_rows
from svvision.engine import ExperimentConfig, load_compact_checkpoint, save_compact_checkpoint
from svvision.layers import SpectralShiftLinear, SpectralShiftMHA
from svvision.models import adapt_vit, build_vit_model, count_parameters

NUM_CLASSES = 10


def tiny_vit() -> VisionTransformer:
    torch.manual_seed(0)
    return VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=2,
                             hidden_dim=16, mlp_dim=32, num_classes=NUM_CLASSES).eval()


@pytest.mark.parametrize("method", ["svvision", "lora"])
@pytest.mark.parametrize("subset", ["all", "attn", "mlp"])
def test_adapted_backbone_matches_original_at_init(method, subset):
    base = tiny_vit()
    adapted = adapt_vit(copy.deepcopy(base), method, NUM_CLASSES, subset).eval()
    adapted.heads.head.load_state_dict(base.heads.head.state_dict())
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(adapted(x), base(x), atol=1e-4)


@pytest.mark.parametrize("method,expected_backbone", [
    ("linear_probe", 0),
    ("svvision", 2 * (4 * 16 + 16 + 16)),   # per block: Q,K,V,out (16 each) + 2 MLP (16 each)
    ("lora", 2 * (4 * 8 * (16 + 16) + 8 * (16 + 32) * 2)),  # rank 8
])
def test_trainable_parameter_counts(method, expected_backbone):
    model = adapt_vit(tiny_vit(), method, NUM_CLASSES)
    assert count_parameters(model)["backbone_trainable"] == expected_backbone


def test_full_ft_trains_everything():
    model = adapt_vit(tiny_vit(), "full_ft", NUM_CLASSES)
    assert all(p.requires_grad for p in model.parameters())


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        adapt_vit(tiny_vit(), "dora", NUM_CLASSES)


@pytest.mark.slow
@pytest.mark.parametrize("method,rank,top_k,expected", [
    ("svvision", 8, None, 55_296),
    ("svvision", 8, 256, 18_432),
    ("lora", 1, None, 165_888),
    ("lora", 8, None, 1_327_104),
])
def test_vit_b16_counts_match_reported_results(method, rank, top_k, expected):
    model = build_vit_model(method, lora_rank=rank, top_k=top_k, pretrained=False)
    assert count_parameters(model)["backbone_trainable"] == expected


def _with_random_deltas(seed):
    model = adapt_vit(tiny_vit(), "svvision", NUM_CLASSES)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return model


def test_merge_adds_deltas():
    a, b = _with_random_deltas(1), _with_random_deltas(2)
    merged = merge_spectral_shifts(a, b)
    m0 = merged.encoder.layers[0]
    assert isinstance(m0.mlp[0], SpectralShiftLinear)
    assert torch.allclose(m0.mlp[0].delta, a.encoder.layers[0].mlp[0].delta
                          + b.encoder.layers[0].mlp[0].delta)
    assert isinstance(m0.self_attention, SpectralShiftMHA)
    assert torch.allclose(m0.self_attention.delta_q,
                          a.encoder.layers[0].self_attention.delta_q
                          + b.encoder.layers[0].self_attention.delta_q)
    assert torch.equal(merged.heads.head.weight, a.heads.head.weight)


def test_merge_interpolates_with_alpha():
    a, b = _with_random_deltas(1), _with_random_deltas(2)
    merged = merge_spectral_shifts(a, b, alpha=0.25)
    d = lambda m: m.encoder.layers[1].mlp[3].delta  # noqa: E731
    assert torch.allclose(d(merged), 0.25 * d(a) + 0.75 * d(b))


def test_merge_requires_spectral_model():
    plain = adapt_vit(tiny_vit(), "linear_probe", NUM_CLASSES)
    with pytest.raises(ValueError):
        merge_spectral_shifts(plain, plain)


def test_splice_head_rows():
    a, b = _with_random_deltas(1), _with_random_deltas(2)
    splice_head_rows(a, b, slice(5, 10))
    assert torch.equal(a.heads.head.weight[5:], b.heads.head.weight[5:])
    assert not torch.equal(a.heads.head.weight[:5], b.heads.head.weight[:5])


@pytest.mark.slow
def test_compact_checkpoint_round_trip(tmp_path):
    cfg = ExperimentConfig(name="t", method="svvision", subset="mlp", num_classes=NUM_CLASSES)
    model = build_vit_model("svvision", NUM_CLASSES, "mlp", pretrained=False)
    with torch.no_grad():
        model.encoder.layers[3].mlp[0].delta.fill_(0.7)
    kb = save_compact_checkpoint(model, tmp_path / "t.pt", cfg)
    assert kb < 200  # deltas + head only, not the 330 MB backbone

    restored, restored_cfg = load_compact_checkpoint(tmp_path / "t.pt", pretrained=False)
    assert restored_cfg == cfg
    assert torch.equal(restored.encoder.layers[3].mlp[0].delta,
                       model.encoder.layers[3].mlp[0].delta)
    assert torch.equal(restored.heads.head.weight, model.heads.head.weight)
