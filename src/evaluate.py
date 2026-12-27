"""Evaluate a trained checkpoint on the test split.

Prints accuracy and macro precision / recall / F1, a per-class report, and
saves a confusion-matrix plot plus a JSON file with every number.

Example:
    python evaluate.py --weights ../models/swsnet.pth
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import datasets

from config import DATA_DIR, ROOT_DIR
from dataset import eval_transform
from model import load_model


def plot_confusion(cm: np.ndarray, classes: list[str], path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    thresh = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, name = load_model(args.weights, device)
    test_ds = datasets.ImageFolder(os.path.join(args.data_dir, "test"), eval_transform())
    if test_ds.classes != classes:
        raise SystemExit(f"Test folders {test_ds.classes} do not match model classes {classes}")
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(1).cpu()
            y_true += labels.tolist()
            y_pred += preds.tolist()

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    print(f"{name} on {len(y_true)} test images")
    print(f"Accuracy {acc:.4f} | Precision {prec:.4f} | Recall {rec:.4f} | F1 {f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, name.lower().replace("-", ""))
    plot_confusion(cm, classes, stem + "_confusion_matrix.png", f"{name} confusion matrix")
    with open(stem + "_metrics.json", "w") as f:
        json.dump({"model": name, "classes": classes, "accuracy": acc, "precision": prec,
                   "recall": rec, "f1": f1, "confusion_matrix": cm.tolist()}, f, indent=2)
    print(f"Saved results to {args.out_dir}/")


if __name__ == "__main__":
    main()
