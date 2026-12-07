"""Package the chosen checkpoint (CPU weights + metadata) for the API."""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
ckpt = torch.load(ROOT / "models" / "crop176_176_seed2.pt", map_location="cpu")
state = {k: v.detach().cpu().clone() for k, v in ckpt["state"].items()}
torch.save(
    {
        "state_dict": state,
        "arch": ckpt["model"],
        "crop": ckpt["crop"],
        "size": ckpt["size"],
        "num_classes": 10,
    },
    ROOT / "models" / "final.pt",
)
print("saved models/final.pt")
