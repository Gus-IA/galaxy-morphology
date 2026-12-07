"""Galaxy morphology API: upload an image and get the class probabilities."""

import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_PATH = Path(__file__).resolve().parent / "models" / "final.pt"
CLASSES = [
    "Disturbed",
    "Merging",
    "Round smooth",
    "In-between round smooth",
    "Cigar shaped smooth",
    "Barred spiral",
    "Unbarred tight spiral",
    "Unbarred loose spiral",
    "Edge-on, no bulge",
    "Edge-on, with bulge",
]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
MAX_BYTES = 5 * 1024 * 1024


def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.0), nn.Linear(model.fc.in_features, ckpt["num_classes"])
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["crop"]


model, CROP = load_model()
app = FastAPI(title="galaxy-morphology")


def preprocess(image: Image.Image) -> torch.Tensor:
    """Same steps as in training: 256x256 image, center crop, ImageNet normalization."""
    image = image.convert("RGB")
    if image.size != (256, 256):
        image = image.resize((256, 256), Image.BILINEAR)
    lo = (256 - CROP) // 2
    arr = np.asarray(image)[lo : lo + CROP, lo : lo + CROP].copy()
    x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255
    return ((x - MEAN) / STD).unsqueeze(0)


@app.get("/")
def index():
    return {
        "service": "galaxy-morphology",
        "usage": "POST an image to /predict",
        "docs": "/docs",
        "classes": CLASSES,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 5 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The file is not a valid image")

    with torch.inference_mode():
        probs = torch.softmax(model(preprocess(image)), dim=1)[0]
    order = probs.argsort(descending=True)
    return {
        "prediction": CLASSES[int(order[0])],
        "probability": round(float(probs[order[0]]), 4),
        "top3": [
            {"class": CLASSES[int(i)], "probability": round(float(probs[i]), 4)}
            for i in order[:3]
        ],
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
    }
