"""One CPU step at the standard resolution using only pilot training images."""

import json
from unittest.mock import patch

import torch

from .data import ROOT, load_split
from .train import ARMS, SEEDS, Trainer, build_model, config, sample


def run():
    base = ROOT / ".cache/s3f/pilot"
    rows = load_split(base, "pilot", "train")
    pair = [r for r in rows if r["overlap"] >= 0.2][:4]
    empty = next(r for r in rows if not r["labels"])
    batch = [sample(base / "train", r, True, True) for r in (pair[0], pair[-1], empty)]
    mix = {**ARMS["paired_risk"], "QUALITY": "film", "MASK_WEIGHT": 0.25}
    torch.manual_seed(SEEDS[0])
    with patch.dict(ARMS, {"check": mix}):
        cfg = config("pilot", "check", SEEDS[0], "cpu")
    model = build_model(cfg)
    opt = Trainer.build_optimizer(cfg, model)
    loss = model.train()(batch)
    sum(loss.values()).backward()
    if not all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    ):
        raise RuntimeError("Non-finite gradient")
    opt.step()
    with torch.no_grad():
        prediction = model.eval()([sample(base / "train", pair[0])])[0]["instances"]
    return {
        "shape": list(batch[0]["image"].shape),
        "mode": "single CPU optimizer step only",
        "heads": model.num_heads,
        "proposals": model.num_proposals,
        "params": sum(p.numel() for p in model.parameters()),
        "seed": cfg.SEED,
        "instances": len(prediction),
        "finite": bool(torch.isfinite(prediction.scores).all()),
        "losses": {k: v.item() for k, v in loss.items()},
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
