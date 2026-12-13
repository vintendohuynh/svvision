from pathlib import Path

import pytest
import torch.nn as nn

from svvision.cli import build_parser
from svvision.engine import ExperimentConfig, append_result, make_optimizer
from svvision.plots import make_all

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_every_config_loads(path):
    cfg = ExperimentConfig.from_file(path)
    assert cfg.name == path.stem


def test_overrides_and_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("method: lora\nlora_rank: 4\nclass_range: [0, 50]\n")
    cfg = ExperimentConfig.from_file(p, epochs=1, data_root=None)
    assert (cfg.method, cfg.lora_rank, cfg.epochs, cfg.class_range) == ("lora", 4, 1, (0, 50))
    assert cfg.data_root == "./data"
    p.write_text("lr: 0.1\n")
    with pytest.raises(ValueError, match="lr"):
        ExperimentConfig.from_file(p)


def test_optimizer_uses_method_learning_rates():
    model = nn.Module()
    model.backbone = nn.Linear(2, 2)
    model.heads = nn.Module()
    model.heads.head = nn.Linear(2, 2)
    opt = make_optimizer(model, ExperimentConfig(method="svvision"))
    assert [g["lr"] for g in opt.param_groups] == [3e-3, 1e-3]
    model.backbone.requires_grad_(False)
    opt = make_optimizer(model, ExperimentConfig(method="linear_probe"))
    assert [g["lr"] for g in opt.param_groups] == [1e-3]


def test_append_result_keeps_history(tmp_path):
    f = tmp_path / "runs.json"
    append_result({"a": 1}, f)
    append_result({"a": 2}, f)
    assert f.read_text().count('"a"') == 2


def test_cli_parses_every_command():
    parser = build_parser()
    assert parser.parse_args(["train", "configs/svvision_all.yaml"]).command == "train"
    assert parser.parse_args(["scale", "x.pt", "--scales", "0.5", "1"]).scales == [0.5, 1.0]
    assert parser.parse_args(["merge", "--alpha", "0.5"]).alpha == 0.5
    assert parser.parse_args(["plot"]).out_dir == "docs/figures"


def test_figures_render_from_recorded_results(tmp_path):
    written = make_all(ROOT / "results", tmp_path)
    assert {p.name for p in written} == {
        "accuracy_vs_params.png", "training_curves.png", "topk_ablation.png",
        "spectral_scaling.png"}
    assert all(p.stat().st_size > 10_000 for p in written)
