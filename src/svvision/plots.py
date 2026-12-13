"""Figures for the README, drawn from the JSON files in ``results/``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Colour follows the method family; markers repeat it so colour is never the only cue.
FAMILY = {
    "svvision": ("#257de0", "o", "SVVision"),
    "lora": ("#f47230", "s", "LoRA"),
    "full_ft": ("#00a888", "D", "Full fine-tune"),
    "linear_probe": ("#8c8c8c", "^", "Linear probe"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _label(run: dict) -> str:
    if run["method"] == "lora":
        return f"LoRA r={run['lora_rank']}"
    if run["method"] == "svvision":
        return "SVVision" if run["subset"] == "all" else f"SVVision ({run['subset']} only)"
    return FAMILY[run["method"]][2]


def _human(x, _=None) -> str:
    for div, unit in ((1e6, "M"), (1e3, "K")):
        if x >= div:
            return f"{x / div:.3g}{unit}"
    return f"{x:g}"


def plot_accuracy_vs_params(runs: list[dict], path: Path) -> None:
    """Accuracy against trainable backbone parameters (log scale), full-rank runs only."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    offsets = {"SVVision (mlp only)": (8, -12), "SVVision (attn only)": (8, -2),
               "SVVision": (8, 2), "LoRA r=8": (-9, -3), "Full fine-tune": (-8, -14)}
    seen = set()
    for run in runs:
        if run["top_k"] is not None or run.get("class_range"):
            continue
        color, marker, family = FAMILY[run["method"]]
        x = max(run["backbone_params"], 1)
        ax.scatter(x, run["best_top1_acc"], s=64, color=color, marker=marker, zorder=3,
                   edgecolor="white", linewidth=1.5,
                   label=family if family not in seen else None)
        seen.add(family)
        name = _label(run)
        dx, dy = offsets.get(name, (8, -4))
        ax.annotate(f"{name}  {run['best_top1_acc']:.1f}%", (x, run["best_top1_acc"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=TEXT,
                    ha="right" if dx < 0 else "left")
    ax.set_xscale("symlog", linthresh=1e3)
    ax.set_xlim(-250, 3e8)
    ax.set_xticks([0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    ax.xaxis.set_major_formatter(FuncFormatter(_human))
    ax.set_xlabel("Trainable backbone parameters (log scale; head excluded)")
    ax.set_ylabel("CIFAR-100 test top-1 (%)")
    ax.set_title("Accuracy vs. trainable backbone parameters")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(runs: list[dict], path: Path) -> None:
    """Test accuracy per epoch for the four headline runs."""
    keep = ["full_ft", "lora_r8", "svvision_all", "linear_probe"]
    by_name = {r["name"]: r for r in runs if "history" in r}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name in keep:
        run = by_name.get(name)
        if not run:
            continue
        color, marker, _ = FAMILY[run["method"]]
        acc = run["history"]["test_acc"]
        epochs = range(1, len(acc) + 1)
        ax.plot(epochs, acc, color=color, marker=marker, markersize=6, linewidth=2,
                markeredgecolor="white", label=_label(run))
        dy = -7 if run["method"] == "lora" else (4 if run["method"] == "full_ft" else 0)
        ax.annotate(f"{_label(run)}  {acc[-1]:.1f}%", (len(acc), acc[-1]), xytext=(8, dy),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(1, 6))
    ax.set_xlim(0.8, 6.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CIFAR-100 test top-1 (%)")
    ax.set_title("Test accuracy by epoch")
    fig.savefig(path)
    plt.close(fig)


def plot_scaling(scaling: dict, path: Path) -> None:
    """Accuracy when the learned shifts are scaled by s at inference."""
    items = sorted((float(s), a) for s, a in scaling["accuracy_by_scale"].items())
    xs, ys = zip(*items)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(xs, ys, color=FAMILY["svvision"][0], marker="o", markersize=6, linewidth=2,
            markeredgecolor="white")
    for x, y in items:
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.axvline(1.0, color=TEXT_2, linewidth=1, linestyle=":")
    ax.set_xticks(xs)
    ax.set_ylim(min(ys) - 2, max(ys) + 2)
    ax.set_xlabel("Shift scale s at inference  (s = 1 is how it was trained)")
    ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Scaling the spectral shift without retraining")
    fig.savefig(path)
    plt.close(fig)


def plot_topk(runs: list[dict], path: Path) -> None:
    """Accuracy when only the top-k singular values of each matrix are kept."""
    pts = []
    for run in runs:
        if run["method"] == "svvision" and run["subset"] == "all" and not run.get("class_range"):
            k = run["top_k"] or 768
            pts.append((k, run["best_top1_acc"], run["backbone_params"]))
    pts.sort()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = [f"k={k}" + (" (full)" if k == 768 else "") for k, _, _ in pts]
    bars = ax.bar(labels, [a for _, a, _ in pts], width=0.5, color=FAMILY["svvision"][0])
    for bar, (_, a, p) in zip(bars, pts):
        ax.annotate(f"{a:.1f}%\n{_human(p)} params", (bar.get_x() + bar.get_width() / 2, a),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5,
                    color=TEXT)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Truncated SVD: keeping the top-k singular values")
    fig.savefig(path)
    plt.close(fig)


def make_all(results_dir: str | Path = "results", out_dir: str | Path = "docs/figures") -> list[Path]:
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    runs_file = results_dir / "runs.json"
    if runs_file.exists():
        runs = json.loads(runs_file.read_text())
        for fn, name in ((plot_accuracy_vs_params, "accuracy_vs_params.png"),
                         (plot_training_curves, "training_curves.png"),
                         (plot_topk, "topk_ablation.png")):
            fn(runs, out_dir / name)
            written.append(out_dir / name)
    scaling_file = results_dir / "scaling.json"
    if scaling_file.exists():
        plot_scaling(json.loads(scaling_file.read_text()), out_dir / "spectral_scaling.png")
        written.append(out_dir / "spectral_scaling.png")
    return written
