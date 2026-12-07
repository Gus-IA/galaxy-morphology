"""Save a few test images as PNG files, to try the API."""

from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NAMES = [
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
splits = np.load(ROOT / "data" / "splits.npz")
(ROOT / "examples").mkdir(exist_ok=True)

with h5py.File(ROOT / "data" / "Galaxy10_DECals.h5", "r") as f:
    labels = np.array(f["ans"])
    for c in (2, 5, 8, 9):
        idx = int(next(i for i in splits["test"] if labels[i] == c))
        Image.fromarray(f["images"][idx]).save(ROOT / "examples" / f"class{c}.png")
        print(f"examples/class{c}.png -> {NAMES[c]}")
