"""Data loading, models and training loop for the Galaxy10 experiments."""

import copy
import time
from pathlib import Path
import gc

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Galaxy10_DECals.h5"
SPLITS = ROOT / "data" / "splits.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
GALAXY = ([0.111, 0.101, 0.098], [0.147, 0.140, 0.134])  # train-split statistics
torch.backends.cudnn.benchmark = True


def load_labels():
    with h5py.File(DATA, "r") as f:
        return np.array(f["ans"])


def load_images(crop=256, size=128):
    """Center-crop to `crop` pixels, resize to `size`, and cache the result."""
    cache = ROOT / "data" / f"cache_c{crop}_s{size}.npy"
    if cache.exists():
        return np.load(cache)
    with h5py.File(DATA, "r") as f:
        raw = f["images"][:]
    lo = (256 - crop) // 2
    out = np.empty((len(raw), size, size, 3), dtype=np.uint8)
    for s in range(0, len(raw), 512):
        batch = torch.from_numpy(raw[s : s + 512, lo : lo + crop, lo : lo + crop])
        batch = batch.permute(0, 3, 1, 2).float()
        if crop != size:
            batch = F.interpolate(
                batch,
                size=(size, size),
                mode="bilinear",
                antialias=True,
                align_corners=False,
            )
        out[s : s + 512] = (
            batch.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        )
    np.save(cache, out)
    return out


class GalaxyDataset(Dataset):
    def __init__(self, images, labels, indices, augment, mean, std):
        self.images, self.labels, self.indices = images, labels, indices
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        # Galaxies have no preferred orientation: flips and rotations are safe
        self.aug = (
            v2.Compose(
                [
                    v2.RandomHorizontalFlip(),
                    v2.RandomVerticalFlip(),
                    v2.RandomRotation(180),
                ]
            )
            if augment
            else None
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        x = torch.from_numpy(self.images[j]).permute(2, 0, 1)  # uint8, CHW
        if self.aug is not None:
            x = self.aug(x)
        x = (x.float() / 255 - self.mean) / self.std
        return x, int(self.labels[j])


def build_model(name, dropout=0.0, n_classes=10):
    if name == "small_cnn":

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        return nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )
    if name == "resnet18":
        m = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.DEFAULT
        )
        m.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_classes)
        )
        return m
    if name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(
            weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT
        )
        m.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, n_classes)
        )
        return m
    raise ValueError(name)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        preds.append(model(x.to(DEVICE, non_blocking=True)).argmax(1).cpu())
        targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def run_experiment(
    name,
    model_name,
    size=128,
    crop=256,
    epochs=12,
    lr=3e-4,
    dropout=0.0,
    batch_size=32,
    class_weights=False,
    augment=True,
    seed=42,
):
    """Train on the train split, select the best epoch on the validation split."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    images, labels = load_images(crop, size), load_labels()
    splits = np.load(SPLITS)
    mean, std = GALAXY if model_name == "small_cnn" else IMAGENET

    train_ds = GalaxyDataset(images, labels, splits["train"], augment, mean, std)
    val_ds = GalaxyDataset(images, labels, splits["val"], False, mean, std)
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    val_dl = DataLoader(val_ds, batch_size=256, num_workers=2, pin_memory=True)

    model = build_model(model_name, dropout).to(DEVICE)
    weight = None
    if class_weights:
        counts = np.bincount(labels[splits["train"]], minlength=10)
        weight = torch.tensor(
            counts.sum() / (10 * counts), dtype=torch.float32, device=DEVICE
        )
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history, best, start = [], {"val_macro_f1": -1.0}, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
        scheduler.step()
        preds, targets = predict(model, val_dl)
        row = {
            "epoch": epoch,
            "train_loss": running / (len(train_dl) * batch_size),
            "val_acc": accuracy_score(targets, preds),
            "val_macro_f1": f1_score(targets, preds, average="macro"),
        }
        history.append(row)
        if row["val_macro_f1"] > best["val_macro_f1"]:
            best = {
                **row,
                "state": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
                "val_preds": preds,
            }
        print(
            f"{name} epoch {epoch:>2}: loss {row['train_loss']:.3f}  "
            f"val acc {row['val_acc']:.3f}  val macro-F1 {row['val_macro_f1']:.3f}"
        )

    del train_dl, val_dl, model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "name": name,
        "model": model_name,
        "size": size,
        "crop": crop,
        "lr": lr,
        "dropout": dropout,
        "class_weights": class_weights,
        "augment": augment,
        "epochs": epochs,
        "best_epoch": best["epoch"],
        "val_acc": best["val_acc"],
        "val_macro_f1": best["val_macro_f1"],
        "seconds": time.time() - start,
        "history": history,
        "state": best["state"],
        "val_preds": best["val_preds"],
    }


def summarize(results):
    cols = [
        "name",
        "model",
        "size",
        "crop",
        "lr",
        "dropout",
        "class_weights",
        "augment",
        "best_epoch",
        "val_acc",
        "val_macro_f1",
        "seconds",
    ]
    df = pd.DataFrame([{c: r[c] for c in cols} for r in results.values()])
    return df.round({"val_acc": 3, "val_macro_f1": 3, "seconds": 0})
