import json

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from svvision import cli, engine
from svvision.data import filter_classes, get_cifar100_loaders, split_train_val
from svvision.engine import ExperimentConfig, run_experiment, train
from svvision.plots import comparable_runs, make_all

CPU = torch.device("cpu")


class FakeCIFAR:
    """Stands in for torchvision's CIFAR100: 200 training and 50 test images."""

    def __init__(self, root, train, download, transform):
        self.targets = [i % 100 for i in range(200 if train else 50)]
        self.transform = transform

    def __len__(self):
        return len(self.targets)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.heads = nn.Module()
        self.heads.head = nn.Linear(4, 3)

    def forward(self, x):
        return self.heads.head(self.backbone(x))


def _loader():
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(12, 4, generator=g), torch.randint(0, 3, (12,), generator=g))
    return DataLoader(data, batch_size=6)


def _script_accuracies(monkeypatch, val, test, valloader):
    """Make evaluate_accuracy return fixed values, and record the head seen at each validation."""
    val, test, heads = iter(val), iter(test), []

    def fake(model, loader, device=None):
        if loader is valloader:
            heads.append(model.heads.head.weight.detach().clone())
            return next(val)
        return next(test)

    monkeypatch.setattr(engine, "evaluate_accuracy", fake)
    return heads


def test_split_is_disjoint_complete_and_repeatable():
    train_idx, val_idx = split_train_val(1000, 100)
    assert len(val_idx) == 100
    assert sorted(train_idx + val_idx) == list(range(1000))
    torch.manual_seed(123)  # the run's seed must not move the split
    assert split_train_val(1000, 100) == (train_idx, val_idx)
    with pytest.raises(ValueError):
        split_train_val(10, 10)


def test_loaders_hold_out_unaugmented_validation_images(monkeypatch):
    monkeypatch.setattr("torchvision.datasets.CIFAR100", FakeCIFAR)
    trainloader, valloader, testloader = get_cifar100_loaders(num_workers=0, val_size=40)
    assert (len(trainloader.dataset), len(valloader.dataset), len(testloader.dataset)) == (160, 40, 50)
    assert not set(trainloader.dataset.indices) & set(valloader.dataset.indices)
    assert "RandomCrop" in repr(trainloader.dataset.dataset.transform)
    assert "RandomCrop" not in repr(valloader.dataset.dataset.transform)

    trainloader, valloader, _ = get_cifar100_loaders(num_workers=0)
    assert len(trainloader.dataset) == 200 and valloader is None


def test_class_range_filters_within_the_split():
    data = FakeCIFAR(None, True, True, None)
    _, val_idx = split_train_val(len(data), 40)
    kept = filter_classes(data, (0, 50), val_idx).indices
    assert set(kept) == {i for i in val_idx if data.targets[i] < 50}


def test_train_restores_the_best_validation_epoch(monkeypatch):
    valloader = _loader()
    heads = _script_accuracies(monkeypatch, [50, 70, 60], [10, 20, 30], valloader)
    model = TinyModel()
    history = train(model, _loader(), _loader(), ExperimentConfig(epochs=3), CPU,
                    log=lambda _: None, valloader=valloader)
    assert history["selected_epoch"] == 2
    assert torch.equal(model.heads.head.weight, heads[1])
    assert not torch.equal(heads[1], heads[2])


@pytest.mark.parametrize("val_size,expected", [
    (5, {"selected_epoch": 1, "val_top1_acc": 70, "test_top1_acc": 10}),
    (0, {"best_top1_acc": 20}),
])
def test_summary_reports_the_right_accuracy(monkeypatch, tmp_path, val_size, expected):
    valloader = _loader() if val_size else None
    monkeypatch.setattr(engine, "get_cifar100_loaders", lambda *a: (_loader(), valloader, _loader()))
    monkeypatch.setattr(engine, "build_vit_model", lambda *a: TinyModel())
    _script_accuracies(monkeypatch, [70, 60], [10, 20], valloader or object())
    cfg = ExperimentConfig(name="t", epochs=2, seed=7, val_size=val_size, output_dir=str(tmp_path))
    _, summary = run_experiment(cfg, CPU, log=lambda _: None)
    accuracy_keys = {"selected_epoch", "val_top1_acc", "test_top1_acc", "best_top1_acc"}
    assert {k: v for k, v in summary.items() if k in accuracy_keys} == expected
    assert (summary["seed"], summary["val_size"]) == (7, val_size)
    assert (tmp_path / "t_seed7.pt").exists()


def test_train_command_runs_every_config_for_every_seed(monkeypatch, tmp_path):
    seen = []

    def fake_run(cfg):
        seen.append((cfg.name, cfg.seed, cfg.val_size))
        return None, {"name": cfg.name}

    monkeypatch.setattr(engine, "run_experiment", fake_run)
    for name in ("a", "b"):
        (tmp_path / f"{name}.yaml").write_text(f"name: {name}\n")
    configs = [str(tmp_path / "a.yaml"), str(tmp_path / "b.yaml")]
    cli.main(["train", *configs, "--seed", "0", "1", "--val-size", "0", "--results-dir", str(tmp_path)])
    assert seen == [("a", 0, 0), ("b", 0, 0), ("a", 1, 0), ("b", 1, 0)]


def _run(name, seed, acc, method="svvision", **extra):
    return {"name": name, "method": method, "subset": "all", "top_k": None, "lora_rank": 8,
            "class_range": None, "backbone_params": 55296, "seed": seed, "val_size": 5000,
            "test_top1_acc": acc, "history": {"test_acc": [acc - 1, acc]}, **extra}


def test_comparable_runs_separates_protocols_and_drops_repeats():
    old = {"name": "a", "best_top1_acc": 80.0}
    assert comparable_runs([old]) == [old]
    split = _run("s", 0, 45.0, class_range=[0, 50])
    first, rerun, other = _run("a", 0, 70.0), _run("a", 0, 71.0), _run("a", 1, 72.0)
    assert comparable_runs([old, split, first, other, rerun], log=lambda _: None) == [rerun, other]


def test_figures_render_with_several_seeds(tmp_path):
    runs = [_run("svvision_all", s, 87.0 + s / 10) for s in range(3)]
    runs += [_run("lora_r8", s, 88.5 + s / 10, method="lora", backbone_params=1327104) for s in range(3)]
    runs += [_run("svvision_k256", 0, 85.9, top_k=256, backbone_params=18432)]
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    assert len(make_all(tmp_path, tmp_path / "figures")) == 3
