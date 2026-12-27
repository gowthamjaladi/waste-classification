"""Class lists, file paths, image settings and training hyper-parameters.

The class order is the order ``torchvision.datasets.ImageFolder`` assigns
(alphabetical folder names). The trained weights depend on this order, so
never re-order these lists.
"""

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")        # train/ and test/ folders
MODELS_DIR = os.path.join(ROOT_DIR, "models")    # .pth weights

# SWS-Net (proposed model): 11 classes. "white-glass" from the Kaggle
# "Garbage Classification (12 classes)" dataset is excluded.
SWSNET_CLASSES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
]

# RWC-Net (baseline re-implementation): 9 classes.
RWCNET_CLASSES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "metal",
    "paper",
    "plastic",
    "trash",
]

# Classes in the raw Kaggle dataset that are not used by SWS-Net.
EXCLUDED_CLASSES = ["white-glass"]

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Training set-up from Table 3.2 / 3.3 of the project report.
BATCH_SIZE = 32
EPOCHS = 20
ROTATION_DEGREES = 30
COLOR_JITTER = 0.2  # brightness, contrast and saturation
TRAIN_SPLIT = 0.8
SEED = 42
