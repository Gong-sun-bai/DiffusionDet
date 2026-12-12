"""Post-hoc, oracle-ROI diagnostic for the CPU study. Never used to select the detector."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from torchvision.ops import roi_align

from .data import ROOT, file_hash, load_split, read_json, write_json
from .decision import paired_interval, run_dir
from .train import SEEDS, build_model, config, sample

METHODS = ("flow", "roi", "support", "exclusive", "shuffle")


@torch.no_grad()
def embed(base, rows, folder, arm):
    proof = read_json(folder / "trained.json")
    if (
        proof["profile"] != "cpu"
        or proof["arm"] != arm
        or proof["data"] != file_hash(base / "manifest.json")
        or proof["weights"] != file_hash(folder / "final.pth")
    ):
        raise ValueError("Wrong weights or dataset")
    model = build_model(config("cpu", arm, SEEDS[0], "cpu", False))
    model.load_state_dict(
        torch.load(folder / "final.pth", weights_only=True, map_location="cpu")
    )
    model.eval()
    bank = {}
    signals = [r for r in rows if r["labels"]]
    for start in range(0, len(signals), 6):
        block = signals[start : start + 6]
        inputs = [sample(base / "tune", r, training=True) for r in block]
        images, _ = model.preprocess_image(inputs)
        p2 = model.backbone(images.tensor)["p2"]
        boxes = [x["instances"].gt_boxes.tensor for x in inputs]
        pooled = roi_align(
            p2, boxes, (3, 3), spatial_scale=0.25, sampling_ratio=2, aligned=True
        )
        pooled = normalize(pooled.mean((2, 3)), dim=1)
        for r, z in zip(block, pooled.split([len(b) for b in boxes])):
            group = bank.setdefault(f"{r['noise']}_{r['snr_db']}", {})
            for a, v in zip(r["labels"], z):
                group[(a["category_id"], r["scene_id"], a["component"])] = v
    return bank


def retrieval(bank):
    ref = bank["awgn_6"]
    keys = sorted(ref)
    gallery = torch.stack([ref[k] for k in keys])
    classes = torch.tensor([k[0] for k in keys])
    eligible = classes[:, None] == classes[None, :]
    chance = (1.0 / eligible.sum(1)).mean().item()
    per_view = {}
    scenes = {}
    for name, group in bank.items():
        if name == "awgn_6":
            continue
        if set(group) != set(keys):
            raise ValueError("Unpaired query")
        sim = torch.stack([group[k] for k in keys]) @ gallery.T
        sim[~eligible] = -torch.inf
        correct = sim.argmax(1) == torch.arange(len(keys))
        same = sim.diag()
        wrong = (
            sim.masked_fill(torch.eye(len(keys), dtype=torch.bool), -torch.inf)
            .max(1)
            .values
        )
        per_view[name] = {
            "hits": int(correct.sum()),
            "queries": len(keys),
            "top1": float(correct.float().mean()),
            "cosine_margin": float((same - wrong).mean()),
        }
        if name != "awgn_-10":
            for (_, scene, _), hit in zip(keys, correct.tolist()):
                pair = scenes.setdefault(scene, [0, 0])
                pair[0] += int(hit)
                pair[1] += 1
    hits, n = np.asarray(list(scenes.values())).sum(0)
    return {
        "views": per_view,
        "top1_shift": float(hits / n),
        "queries": int(n),
        "chance": chance,
    }, scenes


def run(root):
    base = ROOT / ".cache/s3f/cpu"
    rows = load_split(base, "cpu", "tune")
    result = {}
    for arm in METHODS:
        folder = run_dir(root, arm, SEEDS[0])
        scores, scenes = retrieval(embed(base, rows, folder, arm))
        if arm == "flow":
            control = scenes
        scores["delta_ci95"] = paired_interval([(control, scenes)])
        result[arm] = scores
        print(arm, scores["top1_shift"], scores["delta_ci95"], flush=True)
    write_json(root / "oracle-retrieval.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study_root", type=Path, help="CPU screen directory containing per-arm runs"
    )
    run(parser.parse_args().study_root)
