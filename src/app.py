"""Flask web app: upload a waste photo, get its category and recyclability advice.

Run from inside src/:
    python app.py                                   # uses ../models/rwc_net11.pth
    WEIGHTS=../models/swsnet.pth python app.py      # any checkpoint from train.py

The model type (SWS-Net or RWC-Net) and class list are read from the weights
file, so the same app serves both.
"""

from __future__ import annotations

import base64
import io
import os

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from config import MODELS_DIR
from dataset import eval_transform
from model import load_model
from waste_info import get_info

WEIGHTS = os.environ.get("WEIGHTS", os.path.join(MODELS_DIR, "rwc_net11.pth"))
ALLOWED = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads


class WastePredictor:
    """Loads a checkpoint once and classifies PIL images."""

    def __init__(self, weights_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.classes, self.model_name = load_model(weights_path, self.device)
        self.transform = eval_transform()

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = self.model(x).exp().squeeze(0).cpu()  # model ends in LogSoftmax
        top = torch.topk(probs, k=min(top_k, len(self.classes)))
        ranked = [{"category": self.classes[i], "confidence": round(float(p), 4)}
                  for p, i in zip(top.values, top.indices)]
        category = ranked[0]["category"]
        return {
            "model": self.model_name,
            "category": category,
            "confidence": ranked[0]["confidence"],
            "top_k": ranked,
            "info": get_info(category),
        }


_predictor: WastePredictor | None = None


def get_predictor() -> WastePredictor:
    """Load the model on first use."""
    global _predictor
    if _predictor is None:
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(
                f"Model weights not found at '{WEIGHTS}'. Download rwc_net11.pth from the "
                "GitHub release into the models/ folder, or train a model with train.py.")
        _predictor = WastePredictor(WEIGHTS)
    return _predictor


def _read_upload():
    file = request.files.get("file")
    if file is None or file.filename == "":
        raise ValueError("Please choose an image to upload.")
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported file type '.{ext}'. Use one of: {', '.join(sorted(ALLOWED))}.")
    raw = file.read()
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise ValueError("That file could not be read as an image.")
    return image, raw, file.mimetype or "image/jpeg"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        image, raw, mime = _read_upload()
        result = get_predictor().predict(image)
    except (ValueError, FileNotFoundError) as e:
        return render_template("index.html", error=str(e)), 400
    preview = f"data:{mime};base64,{base64.b64encode(raw).decode()}"
    return render_template("index.html", result=result, preview=preview)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: `curl -F file=@bottle.jpg http://127.0.0.1:5000/api/predict`."""
    try:
        image, _, _ = _read_upload()
        return jsonify(get_predictor().predict(image))
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="Image is larger than 10 MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
