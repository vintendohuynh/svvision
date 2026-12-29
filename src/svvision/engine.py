"""Training, evaluation, checkpoints and the results log."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from svvision.data import get_cifar100_loaders
from svvision.models import build_vit_model, count_parameters


@dataclass
class ExperimentConfig:
    """One run."""

    name: str = "svvision_all"
    method: str = "svvision"
    subset: str = "all"
    top_k: int | None = None
    lora_rank: int = 8
    num_classes: int = 100
    class_range: tuple[int, int] | None = None
    epochs: int = 5
    batch_size: int = 128
    num_workers: int = 2
    seed: int = 42
    # Training images held out to choose the epoch. 0 trains on all 50,000 and
    # reports the best test accuracy, as the runs without a "val_size" in results/ did.
    val_size: int = 5000
    data_root: str = "./data"
    output_dir: str = "./runs"
    # Learning rates and weight decay per parameter group. SVDiff (Appendix A)
    # uses a learning rate about 1000x larger for the spectral shifts.
    backbone_lr: float | None = None
    head_lr: float | None = None
    backbone_weight_decay: float | None = None
    head_weight_decay: float = 1e-2

    @classmethod
    def from_file(cls, path: str | os.PathLike, **overrides) -> ExperimentConfig:
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        if data.get("class_range") is not None:
            data["class_range"] = tuple(data["class_range"])
        return cls(**data)


# Per method: (backbone lr, head lr, backbone weight decay). Values from the notebook runs.
DEFAULT_HPARAMS = {
    "svvision": (3e-3, 1e-3, 0.0),
    "lora": (5e-4, 1e-3, 1e-2),
    "linear_probe": (None, 1e-3, None),
    "full_ft": (3e-5, 3e-4, 1e-2),
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device):
    # fp16 autocast only on CUDA, as in the original runs.
    return torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


def make_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    d_backbone_lr, d_head_lr, d_backbone_wd = DEFAULT_HPARAMS[cfg.method]
    head_p = list(model.heads.head.parameters())
    backbone_p = [p for n, p in model.named_parameters()
                  if p.requires_grad and not n.startswith("heads.head")]
    groups = [{"params": head_p, "lr": cfg.head_lr or d_head_lr,
               "weight_decay": cfg.head_weight_decay}]
    if backbone_p:
        wd = cfg.backbone_weight_decay if cfg.backbone_weight_decay is not None else d_backbone_wd
        groups.insert(0, {"params": backbone_p, "lr": cfg.backbone_lr or d_backbone_lr,
                          "weight_decay": wd})
    return torch.optim.AdamW(groups)


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device | None = None) -> float:
    """Top-1 accuracy in percent."""
    device = device or next(model.parameters()).device
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with _autocast(device):
            preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def train(model: nn.Module, trainloader: DataLoader, testloader: DataLoader,
          cfg: ExperimentConfig, device: torch.device, log=print,
          valloader: DataLoader | None = None) -> dict:
    """AdamW + cosine schedule. Returns per-epoch loss and accuracies.

    With ``valloader``, the model ends up with the weights of the epoch that has
    the best validation accuracy. Without it, it keeps the last epoch's weights.
    """
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    history = {"loss": [], "test_acc": []}
    best_val, best_state = float("-inf"), None
    if valloader is not None:
        history["val_acc"] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for images, labels in trainloader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with _autocast(device):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
        scheduler.step()
        acc = evaluate_accuracy(model, testloader, device)
        history["loss"].append(round(running / len(trainloader), 4))
        history["test_acc"].append(round(acc, 2))
        val_text = ""
        if valloader is not None:
            val_acc = evaluate_accuracy(model, valloader, device)
            history["val_acc"].append(round(val_acc, 2))
            val_text = f"| Val Top-1 Acc: {val_acc:.2f}% "
            if val_acc > best_val:
                best_val = val_acc
                best_state = {n: p.detach().to("cpu", copy=True)
                              for n, p in model.named_parameters() if p.requires_grad}
                history["selected_epoch"] = epoch
        log(f"Epoch [{epoch:02d}/{cfg.epochs:02d}] | Loss: {history['loss'][-1]:.4f} "
            f"{val_text}| Test Top-1 Acc: {acc:.2f}%")
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return history


def save_compact_checkpoint(model: nn.Module, path: str | os.PathLike,
                            cfg: ExperimentConfig | None = None) -> float:
    """Save only the trainable tensors (adapter + head) and the config. Returns size in KB.

    The frozen backbone, including the SVD factors, is rebuilt from the
    pretrained weights when loading, so it is not stored.
    """
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": dataclasses.asdict(cfg) if cfg else None, "state_dict": state}, path)
    return os.path.getsize(path) / 1024.0


def load_compact_checkpoint(path: str | os.PathLike, pretrained: bool = True,
                            map_location="cpu") -> tuple[nn.Module, ExperimentConfig]:
    """Rebuild the model a compact checkpoint came from and load its weights."""
    ckpt = torch.load(path, map_location=map_location)
    if "state_dict" not in ckpt or ckpt.get("config") is None:
        raise ValueError(f"{path} has no saved config; it was not written by svvision.")
    cfg = ExperimentConfig(**ckpt["config"])
    model = build_vit_model(cfg.method, cfg.num_classes, cfg.subset, cfg.top_k,
                            cfg.lora_rank, pretrained=pretrained)
    missing_trainable = {n for n, p in model.named_parameters() if p.requires_grad} - set(ckpt["state_dict"])
    if missing_trainable:
        raise ValueError(f"Checkpoint is missing trainable tensors: {sorted(missing_trainable)[:5]}")
    model.load_state_dict(ckpt["state_dict"], strict=False)
    return model, cfg


def append_result(result: dict, results_file: str | os.PathLike) -> None:
    """Append one run to a JSON list on disk, keeping earlier runs."""
    path = Path(results_file)
    history = json.loads(path.read_text()) if path.exists() else []
    history.append(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2) + "\n")


def run_experiment(cfg: ExperimentConfig, device: torch.device | None = None,
                   log=print) -> tuple[nn.Module, dict]:
    """Train one configuration, save its compact checkpoint and return a summary row."""
    set_seed(cfg.seed)
    device = device or pick_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    trainloader, valloader, testloader = get_cifar100_loaders(
        cfg.batch_size, cfg.num_workers, cfg.class_range, cfg.data_root, cfg.val_size)
    model = build_vit_model(cfg.method, cfg.num_classes, cfg.subset, cfg.top_k,
                            cfg.lora_rank).to(device)
    params = count_parameters(model)
    log(f"\n=== {cfg.name}: {cfg.method} (subset={cfg.subset}, top_k={cfg.top_k}, "
        f"rank={cfg.lora_rank}, seed={cfg.seed}) on {device} ===")
    log(f"Backbone trainable: {params['backbone_trainable']:,} | Total trainable: "
        f"{params['trainable']:,} ({100 * params['trainable'] / params['total']:.3f}%)")

    start = time.time()
    history = train(model, trainloader, testloader, cfg, device, log, valloader)
    elapsed = time.time() - start

    peak_vram = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
    ckpt_kb = save_compact_checkpoint(
        model, Path(cfg.output_dir) / f"{cfg.name}_seed{cfg.seed}.pt", cfg)
    if valloader is not None:
        epoch = history["selected_epoch"]
        accuracy = {"selected_epoch": epoch, "val_top1_acc": history["val_acc"][epoch - 1],
                    "test_top1_acc": history["test_acc"][epoch - 1]}
    else:
        accuracy = {"best_top1_acc": max(history["test_acc"])}
    summary = {
        "name": cfg.name,
        "method": cfg.method,
        "subset": cfg.subset,
        "top_k": cfg.top_k,
        "lora_rank": cfg.lora_rank,
        "class_range": list(cfg.class_range) if cfg.class_range else None,
        "seed": cfg.seed,
        "val_size": cfg.val_size,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        **accuracy,
        "backbone_params": params["backbone_trainable"],
        "total_trainable_params": params["trainable"],
        "checkpoint_kb": round(ckpt_kb, 1),
        "peak_vram_mb": round(peak_vram, 1),
        "time_sec": round(elapsed, 1),
        "history": history,
    }
    return model, summary
