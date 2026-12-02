"""Open the file, count images per class and save a grid with one example per class."""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Galaxy10_DECals.h5"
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

with h5py.File(DATA, "r") as f:
    print("Datasets:", list(f.keys()))
    print("Images:", f["images"].shape, f["images"].dtype)
    labels = np.array(f["ans"])
    counts = np.bincount(labels, minlength=10)
    for name, n in zip(NAMES, counts):
        print(f"  {name:<26}{n:>6}  ({n / len(labels) * 100:.1f}%)")

    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for c, ax in enumerate(axes.ravel()):
        ax.imshow(f["images"][int(np.where(labels == c)[0][0])])
        ax.set_title(NAMES[c], fontsize=9)
        ax.axis("off")

(ROOT / "docs").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig(ROOT / "docs" / "examples.png", dpi=100)
print("Saved docs/examples.png")
