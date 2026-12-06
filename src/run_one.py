"""Run one experiment in its own process and save the results to disk."""

import argparse
import json
from pathlib import Path

import torch

import galaxy

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="resnet18")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    r = galaxy.run_experiment(
        a.name,
        a.model,
        size=a.size,
        crop=a.crop,
        epochs=a.epochs,
        lr=a.lr,
        dropout=a.dropout,
        seed=a.seed,
    )
    torch.save(
        {"state": r["state"], "model": a.model, "size": a.size, "crop": a.crop},
        ROOT / "models" / f"{a.name}.pt",
    )
    summary = {k: v for k, v in r.items() if k not in ("state", "val_preds")}
    summary["val_preds"] = r["val_preds"].tolist()
    (ROOT / "results" / f"{a.name}.json").write_text(json.dumps(summary))
    print("saved", a.name, round(r["val_acc"], 3), round(r["val_macro_f1"], 3))


if __name__ == "__main__":
    main()
