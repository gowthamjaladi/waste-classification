"""Turn the raw Kaggle dataset into data/train and data/test folders.

Dataset: "Garbage Classification (12 classes)" on Kaggle
https://www.kaggle.com/datasets/mostafaabla/garbage-classification

Steps (Section 3.2.3 and the paper's "Data Cleaning" section):
  1. keep only the classes the chosen model uses ("white-glass" is dropped
     for SWS-Net; RWC-Net also drops "green-glass" and "shoes"),
  2. skip files that cannot be opened as images,
  3. shuffle with a fixed seed and split each class 80 % / 20 %,
  4. copy (or symlink) the files into <out>/train/<class> and <out>/test/<class>.

Example:
    python prepare_dataset.py --src ~/Downloads/garbage_classification
"""

from __future__ import annotations

import argparse
import os
import random
import shutil

from PIL import Image

from config import DATA_DIR, RWCNET_CLASSES, SEED, SWSNET_CLASSES, TRAIN_SPLIT

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_valid_image(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="folder that contains one sub-folder per class")
    p.add_argument("--out", default=DATA_DIR)
    p.add_argument("--model", choices=["swsnet", "rwcnet"], default="swsnet")
    p.add_argument("--split", type=float, default=TRAIN_SPLIT, help="train fraction")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--symlink", action="store_true", help="symlink instead of copying")
    args = p.parse_args()

    classes = SWSNET_CLASSES if args.model == "swsnet" else RWCNET_CLASSES
    missing = [c for c in classes if not os.path.isdir(os.path.join(args.src, c))]
    if missing:
        raise SystemExit(f"Class folders not found in {args.src}: {missing}")

    rng = random.Random(args.seed)
    totals = {"train": 0, "test": 0}
    print(f"{'class':<12} {'train':>6} {'test':>6} {'skipped':>8}")
    for cls in classes:
        src_dir = os.path.join(args.src, cls)
        files = sorted(f for f in os.listdir(src_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXT)
        good = [f for f in files if is_valid_image(os.path.join(src_dir, f))]
        rng.shuffle(good)
        n_train = round(len(good) * args.split)
        for split, names in (("train", good[:n_train]), ("test", good[n_train:])):
            dst_dir = os.path.join(args.out, split, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for name in names:
                src, dst = os.path.join(src_dir, name), os.path.join(dst_dir, name)
                if os.path.exists(dst):
                    continue
                if args.symlink:
                    os.symlink(os.path.abspath(src), dst)
                else:
                    shutil.copy2(src, dst)
            totals[split] += len(names)
        print(f"{cls:<12} {n_train:>6} {len(good) - n_train:>6} {len(files) - len(good):>8}")
    print(f"{'total':<12} {totals['train']:>6} {totals['test']:>6}")


if __name__ == "__main__":
    main()
