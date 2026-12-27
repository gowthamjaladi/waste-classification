"""Image transforms and data loaders (Section 3.2.3 of the report)."""

from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (BATCH_SIZE, COLOR_JITTER, IMAGE_SIZE, IMAGENET_MEAN,
                     IMAGENET_STD, ROTATION_DEGREES)


def train_transform() -> transforms.Compose:
    """Resize, flip, rotate (±30°), colour-jitter (0.2) and normalise."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(ROTATION_DEGREES),
        transforms.ColorJitter(brightness=COLOR_JITTER, contrast=COLOR_JITTER,
                               saturation=COLOR_JITTER),
        transforms.ToTensor(),  # scales pixels to [0, 1] (rescale 1./255)
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform() -> transforms.Compose:
    """Deterministic transform used for testing and inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_loaders(data_dir: str, batch_size: int = BATCH_SIZE, num_workers: int = 2):
    """Build train/test loaders from ``data_dir/train`` and ``data_dir/test``.

    Each split holds one sub-folder per class, as written by
    ``prepare_dataset.py``.
    """
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), train_transform())
    test_ds = datasets.ImageFolder(os.path.join(data_dir, "test"), eval_transform())
    if train_ds.classes != test_ds.classes:
        raise ValueError("train/ and test/ must contain the same class folders")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader, train_ds.classes
