"""Train SWS-Net (DenseNet161 + MobileNetV2) or the RWC-Net baseline.

Example:
    python prepare_dataset.py --src /path/to/garbage_classification
    python train.py --model swsnet --epochs 20

Defaults follow the project report: 224x224 inputs, batch size 32, Adam,
20 epochs, ImageNet-pretrained backbones, flip / ±30° rotation / 0.2 colour
jitter augmentation. Optional extras described in the paper (label smoothing,
L2 weight decay, learning-rate decay on plateau, gradient clipping, warm-up)
are available as flags.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from config import BATCH_SIZE, DATA_DIR, EPOCHS, MODELS_DIR, SEED
from dataset import make_loaders
from model import HybridWasteNet

ARCH = {"swsnet": "densenet161", "rwcnet": "densenet201"}


def smoothed_nll(log_probs: torch.Tensor, target: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Cross-entropy on log-probabilities, with optional label smoothing.

    The model already ends in LogSoftmax, so NLL loss here equals
    CrossEntropyLoss on raw logits (passing log-probs to CrossEntropyLoss
    would apply softmax twice).
    """
    nll = F.nll_loss(log_probs, target)
    if smoothing <= 0:
        return nll
    return (1 - smoothing) * nll - smoothing * log_probs.mean(dim=1).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        loss_sum += F.nll_loss(out, labels, reduction="sum").item()
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=DATA_DIR, help="folder with train/ and test/ sub-folders")
    p.add_argument("--model", choices=ARCH, default="swsnet")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Adam learning rate (the report lists 1e-3 in Table 3.3 and 1e-5 in Sec. 3.4)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="L2 weight decay")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=0.0, help="max gradient norm (0 = off)")
    p.add_argument("--warmup-epochs", type=int, default=0, help="linear LR warm-up epochs")
    p.add_argument("--no-pretrained", action="store_true", help="train backbones from scratch")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=None, help="checkpoint path (default models/<model>.pth)")
    args = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out_path = args.out or os.path.join(MODELS_DIR, f"{args.model}.pth")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    train_loader, test_loader, classes = make_loaders(args.data_dir, args.batch_size, args.workers)
    print(f"Device: {device} | classes ({len(classes)}): {classes}")
    print(f"Train images: {len(train_loader.dataset)} | test images: {len(test_loader.dataset)}")

    model = HybridWasteNet(len(classes), densenet=ARCH[args.model],
                           pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history, best_acc = [], 0.0
    for epoch in range(1, args.epochs + 1):
        if args.warmup_epochs and epoch <= args.warmup_epochs:
            for g in optimizer.param_groups:
                g["lr"] = args.lr * epoch / args.warmup_epochs

        model.train()
        start, running, seen, correct = time.time(), 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = smoothed_nll(out, labels, args.label_smoothing)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            running += loss.item() * labels.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            seen += labels.size(0)

        test_loss, test_acc = evaluate(model, test_loader, device)
        if epoch > args.warmup_epochs:
            plateau.step(test_loss)
        row = {
            "epoch": epoch,
            "train_loss": running / seen,
            "train_acc": correct / seen,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - start, 1),
        }
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | loss {row['train_loss']:.4f} "
              f"acc {row['train_acc']:.4f} | test loss {test_loss:.4f} acc {test_acc:.4f} "
              f"| lr {row['lr']:.2e} | {row['seconds']}s")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), out_path)
            print(f"  saved best model -> {out_path}")

    with open(os.path.splitext(out_path)[0] + "_history.json", "w") as f:
        json.dump({"classes": classes, "args": vars(args), "history": history}, f, indent=2)
    print(f"Best test accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
