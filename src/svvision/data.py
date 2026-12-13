"""CIFAR-100, resized to 224x224 for ViT-B/16."""

from __future__ import annotations

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def cifar100_transforms(train: bool, image_size: int = 224) -> T.Compose:
    """Resize and normalise; the training set also gets random flips and crops."""
    resize = T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR)
    augment = [T.RandomHorizontalFlip(), T.RandomCrop(image_size, padding=16)] if train else []
    return T.Compose([resize, *augment, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def filter_classes(dataset, class_range: tuple[int, int] | None):
    """Keep only labels in ``[low, high)``; labels are not renumbered."""
    if class_range is None:
        return dataset
    low, high = class_range
    return Subset(dataset, [i for i, y in enumerate(dataset.targets) if low <= y < high])


def get_cifar100_loaders(
    batch_size: int = 64,
    num_workers: int = 2,
    class_range: tuple[int, int] | None = None,
    root: str = "./data",
) -> tuple[DataLoader, DataLoader]:
    """Train and test loaders. ``class_range=(0, 50)`` gives one half of Split-CIFAR-100."""
    trainset = torchvision.datasets.CIFAR100(
        root=root, train=True, download=True, transform=cifar100_transforms(train=True))
    testset = torchvision.datasets.CIFAR100(
        root=root, train=False, download=True, transform=cifar100_transforms(train=False))
    trainset, testset = filter_classes(trainset, class_range), filter_classes(testset, class_range)
    pin = torch.cuda.is_available()
    return (
        DataLoader(trainset, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=pin),
        DataLoader(testset, batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=pin),
    )
