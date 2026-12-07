"""Train the final model (ResNet18, center crop 176, seed 2) and save models/final.pt."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import galaxy  # noqa: E402

CONFIG = dict(size=176, crop=176, epochs=12, lr=3e-4, dropout=0.0, seed=2)


def main():
    result = galaxy.run_experiment("final", "resnet18", **CONFIG)
    state = {k: v.detach().cpu().clone() for k, v in result["state"].items()}
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(
        {
            "state_dict": state,
            "arch": "resnet18",
            "crop": 176,
            "size": 176,
            "num_classes": 10,
        },
        ROOT / "models" / "final.pt",
    )
    print(
        f"Saved models/final.pt  (validation accuracy {result['val_acc']:.3f}, "
        f"macro F1 {result['val_macro_f1']:.3f})"
    )


if __name__ == "__main__":
    main()
