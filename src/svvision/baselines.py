"""Classical baselines on frozen ViT [CLS] features: k-NN and logistic regression."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from torchvision.models import ViT_B_16_Weights, vit_b_16

from svvision.data import get_cifar100_loaders
from svvision.engine import pick_device


@torch.no_grad()
def extract_cls_features(vit, loader: DataLoader, device: torch.device):
    """The 768-dim [CLS] embedding before the head, for every image in ``loader``."""
    vit.eval()
    feats, ys = [], []
    for x, y in loader:
        x = vit._process_input(x.to(device))
        cls = vit.class_token.expand(x.shape[0], -1, -1)
        feats.append(vit.encoder(torch.cat([cls, x], dim=1))[:, 0].cpu())
        ys.append(y)
    return torch.cat(feats).numpy(), torch.cat(ys).numpy()


def run_classical_baselines(batch_size: int = 128, num_workers: int = 2,
                            data_root: str = "./data", log=print) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier

    device = pick_device()
    trainloader, _, testloader = get_cifar100_loaders(batch_size, num_workers, root=data_root)
    vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(device)

    log("Extracting frozen ViT-B/16 [CLS] features...")
    X_train, y_train = extract_cls_features(vit, trainloader, device)
    X_test, y_test = extract_cls_features(vit, testloader, device)

    results = {}
    for k in (1, 5):
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(X_train, y_train)
        results[f"{k}-nn"] = round(100 * knn.score(X_test, y_test), 2)
        log(f"Frozen ViT + {k}-NN: {results[f'{k}-nn']:.2f}%")
    clf = LogisticRegression(max_iter=500, C=1.0).fit(X_train, y_train)
    results["logistic_regression"] = round(100 * clf.score(X_test, y_test), 2)
    log(f"Frozen ViT + logistic regression: {results['logistic_regression']:.2f}%")
    return results
