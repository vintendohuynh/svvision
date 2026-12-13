import pytest
import torch
import torch.nn as nn

from svvision.layers import (
    LoRALinear,
    LoRAMHA,
    SpectralShiftLinear,
    SpectralShiftMHA,
    set_spectral_scale,
)

torch.manual_seed(0)
ATOL = 1e-4


@pytest.fixture
def linear():
    return nn.Linear(32, 48)


@pytest.fixture
def mha():
    return nn.MultiheadAttention(32, num_heads=4, batch_first=True).eval()


@pytest.mark.parametrize("wrap", [SpectralShiftLinear, LoRALinear])
def test_linear_wrapper_matches_original_at_init(linear, wrap):
    x = torch.randn(5, 32)
    assert torch.allclose(wrap(linear)(x), linear(x), atol=ATOL)


@pytest.mark.parametrize("wrap", [SpectralShiftMHA, LoRAMHA])
def test_attention_wrapper_matches_original_at_init(mha, wrap):
    x = torch.randn(2, 7, 32)
    expected, _ = mha(x, x, x, need_weights=False)
    actual, _ = wrap(mha).eval()(x, x, x, need_weights=False)
    assert torch.allclose(actual, expected, atol=ATOL)


def test_spectral_linear_trains_only_singular_value_shifts(linear):
    layer = SpectralShiftLinear(linear)
    trainable = {n: p.numel() for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"delta": min(linear.weight.shape)}


def test_spectral_mha_trains_one_shift_per_projection(mha):
    layer = SpectralShiftMHA(mha)
    trainable = {n: p.numel() for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {f"delta_{n}": 32 for n in "qkvo"}


def test_top_k_truncates_the_decomposition(linear):
    layer = SpectralShiftLinear(linear, top_k=4)
    assert layer.delta.numel() == 4
    assert layer.get_weight(torch.float32).shape == linear.weight.shape


def test_delta_changes_singular_values(linear):
    layer = SpectralShiftLinear(linear)
    with torch.no_grad():
        layer.delta.fill_(0.5)
    sv = torch.linalg.svdvals(layer.get_weight(torch.float32))
    assert torch.allclose(sv, torch.linalg.svdvals(linear.weight) + 0.5, atol=1e-3)


def test_relu_keeps_singular_values_non_negative(linear):
    layer = SpectralShiftLinear(linear)
    with torch.no_grad():
        layer.delta.fill_(-1e3)
    assert torch.count_nonzero(layer.get_weight(torch.float32)) == 0


def test_scale_zero_restores_original(linear):
    layer = SpectralShiftLinear(linear)
    with torch.no_grad():
        layer.delta.normal_()
    model = nn.Sequential(layer)
    set_spectral_scale(model, 0.0)
    x = torch.randn(3, 32)
    assert torch.allclose(layer(x), linear(x), atol=ATOL)


def test_gradients_reach_delta(linear):
    layer = SpectralShiftLinear(linear)
    layer(torch.randn(4, 32)).sum().backward()
    assert layer.delta.grad is not None and layer.delta.grad.abs().sum() > 0
