"""CIFAR-100, resized to 224x224 for ViT-B/16."""

from __future__ import annotations

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VAL_SPLIT_SEED = 0


def cifar100_transforms(train: bool, image_size: int = 224) -> T.Compose:
    """Resize and normalise; the training set also gets random flips and crops."""
    resize = T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR)
    augment = [T.RandomHorizontalFlip(), T.RandomCrop(image_size, padding=16)] if train else []
    return T.Compose([resize, *augment, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def filter_classes(dataset, class_range: tuple[int, int] | None, indices: list[int] | None = None):
    """Keep only ``indices`` (default all) with labels in ``[low, high)``; labels are not renumbered."""
    if class_range is None:
        return dataset if indices is None else Subset(dataset, indices)
    low, high = class_range
    indices = range(len(dataset.targets)) if indices is None else indices
    return Subset(dataset, [i for i in indices if low <= dataset.targets[i] < high])


def split_train_val(n: int, val_size: int) -> tuple[list[int], list[int]]:
    """Random train and validation indices. The split is the same for every run seed."""
    if not 0 <= val_size < n:
        raise ValueError(f"val_size must be in [0, {n}), got {val_size}")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(VAL_SPLIT_SEED)).tolist()
    return sorted(order[val_size:]), sorted(order[:val_size])


def get_cifar100_loaders(
    batch_size: int = 64,
    num_workers: int = 2,
    class_range: tuple[int, int] | None = None,
    root: str = "./data",
    val_size: int = 0,
) -> tuple[DataLoader, DataLoader | None, DataLoader]:
    """Train, validation and test loaders.

    ``val_size`` images are held out of the 50,000 training images and are not
    augmented; with 0 the validation loader is ``None``. ``class_range=(0, 50)``
    gives one half of Split-CIFAR-100, and filters all three sets.
    """
    def cifar(train: bool, augment: bool):
        return torchvision.datasets.CIFAR100(
            root=root, train=train, download=True, transform=cifar100_transforms(train=augment))

    def loader(dataset, shuffle: bool) -> DataLoader:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=torch.cuda.is_available())

    trainset, valset = cifar(train=True, augment=True), None
    if val_size:
        train_idx, val_idx = split_train_val(len(trainset), val_size)
        valset = filter_classes(cifar(train=True, augment=False), class_range, val_idx)
        trainset = filter_classes(trainset, class_range, train_idx)
    else:
        trainset = filter_classes(trainset, class_range)
    testset = filter_classes(cifar(train=False, augment=False), class_range)
    return (
        loader(trainset, shuffle=True),
        loader(valset, shuffle=False) if valset is not None else None,
        loader(testset, shuffle=False),
    )
