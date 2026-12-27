# Waste Classification

A deep learning system that classifies a photo of waste into one of **11 categories**
using a hybrid **DenseNet161 + MobileNetV2** network, and tells the user whether the
item is recyclable, which bin it belongs in, how it can be reused, and what harm it
causes if it is not disposed of properly.

Trained on **14,740 images** from the Kaggle *Garbage Classification (12 classes)* dataset
(white-glass excluded), split 80/20 into 11,789 training and 2,951 test images.
Reaches **97.12% accuracy** and a **96.4% F1-score** on the test set.

## Features

- **Hybrid feature fusion**: the same image goes through DenseNet161 (deep, densely
  connected features, 2208-dim) and MobileNetV2 (lightweight features, 1280-dim).
  Both are ImageNet-pretrained, and their feature vectors are concatenated before classification.
- **11 waste classes**: battery, biological, brown-glass, cardboard, clothes, green-glass,
  metal, paper, plastic, shoes, trash. These include household classes that common
  datasets leave out (clothes, shoes, batteries, brown glass, bio-waste).
- **Recyclability knowledge**: every prediction comes with recyclable status,
  disposal bin, usage, reuse ideas, and problems caused if it is not recycled.
- **Robust training**: random flips, ±30° rotation and colour jitter simulate
  different orientations and lighting.
- **Flask web app**: upload an image and get the category, confidence, top-3
  predictions and recyclability advice. There is also a JSON API.

## How it works

```
Waste image
   -> resize 224x224, ImageNet normalisation
   -> DenseNet161  -> 2208-dim features --+
   -> MobileNetV2  -> 1280-dim features --+-> concatenate (3488-dim)
   -> FC 512 + ReLU + Dropout 0.3
   -> FC 11 + Softmax -> waste category
   -> recyclability knowledge base -> recyclable? / bin / reuse / impact
```

## Dataset

[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), Kaggle.

| Class | Train | Test | Total |
|---|---:|---:|---:|
| battery | 756 | 189 | 945 |
| biological | 788 | 197 | 985 |
| brown-glass | 485 | 122 | 607 |
| cardboard | 712 | 179 | 891 |
| clothes | 4,260 | 1,065 | 5,325 |
| green-glass | 503 | 126 | 629 |
| metal | 615 | 154 | 769 |
| paper | 840 | 210 | 1,050 |
| plastic | 692 | 173 | 865 |
| shoes | 1,581 | 396 | 1,977 |
| trash | 557 | 140 | 697 |
| **Total** | **11,789** | **2,951** | **14,740** |

## Project structure

```
waste-classification/
├── models/                      # model weights (.pth), downloaded or trained
└── src/
    ├── config.py                # class lists, paths, image size, hyper-parameters
    ├── model.py                 # hybrid DenseNet + MobileNetV2 network, checkpoint loader
    ├── dataset.py               # transforms, augmentation and data loaders
    ├── prepare_dataset.py       # drops unused classes, removes bad images, 80/20 split
    ├── train.py                 # trains SWS-Net (or the RWC-Net baseline)
    ├── evaluate.py              # accuracy, precision, recall, F1, confusion matrix
    ├── waste_info.py            # recyclability knowledge base for the 11 classes
    ├── app.py                   # Flask web app and JSON API
    ├── templates/index.html     # web page
    └── static/css/styles.css    # page styles
```

## Setup

```bash
pip install torch torchvision flask pillow numpy scikit-learn matplotlib
```

Download the trained weights `rwc_net11.pth` from the
[v1.0.0 release](https://github.com/gowtham26-prg/waste-classification/releases/tag/v1.0.0)
and put them in a `models/` folder at the project root (`mkdir models`). Then run the app from inside `src/`:

```bash
cd src
python app.py          # open http://127.0.0.1:5000
```

On macOS, port 5000 is used by AirPlay, so run `PORT=5050 python app.py` instead.

### Training

```bash
cd src

# build data/train and data/test from the downloaded Kaggle folder
python prepare_dataset.py --src /path/to/garbage_classification

# train SWS-Net (GPU recommended) -> models/swsnet.pth
python train.py --model swsnet --epochs 20

# evaluate on the test split
python evaluate.py --weights ../models/swsnet.pth

# serve the newly trained model
WEIGHTS=../models/swsnet.pth python app.py
```

Training settings: 224×224 images, batch size 32, Adam optimiser, cross-entropy loss,
20 epochs, feature concatenation. Optional flags: `--lr`, `--label-smoothing`,
`--weight-decay`, `--grad-clip`, `--warmup-epochs`.

## Example

Upload a photo of a cardboard box and the app returns:

- **Predicted category:** Cardboard (87% confidence)
- **Recyclable:** Yes, in dry waste / paper recycling
- **Usage:** packaging, recycled paper, DIY crafts
- **Reuse ideas:** reuse boxes for storage or shipping; flatten before recycling
- **Problems if not recycled:** deforestation and excess waste
- **Other possibilities:** paper (9.9%), trash (1.0%)

The same result as JSON:

```bash
curl -F file=@box.jpg http://127.0.0.1:5000/api/predict
```

## Evaluation

| Model | Backbones | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RWC-Net (baseline) | DenseNet201 + MobileNetV2 | 95.01% | 95.04% | 95.01% | 95.01% |
| **SWS-Net (proposed)** | **DenseNet161 + MobileNetV2** | **97.12%** | **96.30%** | **96.50%** | **96.40%** |

Per-class results from the SWS-Net confusion matrix:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| battery | 94.95% | 99.47% | 97.16% |
| biological | 98.98% | 98.48% | 98.73% |
| brown-glass | 95.97% | 97.54% | 96.75% |
| cardboard | 98.30% | 96.65% | 97.46% |
| clothes | 99.62% | 98.59% | 99.10% |
| green-glass | 96.12% | 98.41% | 97.25% |
| metal | 90.00% | 93.51% | 91.72% |
| paper | 98.51% | 94.76% | 96.60% |
| plastic | 96.89% | 90.17% | 93.41% |
| shoes | 95.35% | 98.48% | 96.89% |
| trash | 96.48% | 97.86% | 97.16% |

## Limitations

- **Released weights are the baseline.** `rwc_net11.pth` is the 9-class RWC-Net
  model (no green-glass or shoes). The 11-class SWS-Net has to be trained with `train.py`.
- **Imbalanced data.** Clothes make up 36% of the images, while glass classes have only about 600 each.
- **Shiny surfaces are confused.** Most errors are metal vs battery and plastic vs metal.
- **One object per image.** The dataset shows single items on mostly clean backgrounds,
  so mixed waste or cluttered scenes are out of scope.

## Future work

- Attention-based or weighted feature fusion and larger, more varied training data
- Integration with IoT smart bins with cameras for automatic sorting
- Mobile app and cloud API for real-time use
- More categories such as e-waste and medical waste
- Geospatial analysis to help municipalities plan collection routes
