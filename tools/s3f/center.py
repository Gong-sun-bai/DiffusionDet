"""Frequency-row control with fixed weights and thresholds. CPU diagnostics only use tune."""

import argparse
from pathlib import Path

import torch

from .data import ROOT, file_hash, load_split, read_json, write_json
from .decision import paired_interval, read_run, run_dir
from .evaluate import metrics, predict
from .train import SEEDS, build_model, config, sample


def center(image, level):
    # Time is horizontal. Estimate the background independently on each frequency row.
    row = image[0].median(dim=-1, keepdim=True).values
    return (image - row + level).clamp(0, 255)


def paired_control(base, root, profile, arm, seed, device, split, resume):
    """Evaluate exactly the same weights, calibration and proposal stream with row centering."""
    raw = run_dir(root, arm, seed)
    name = arm + "_center"
    folder = run_dir(root, name, seed)
    ref, _ = read_run(root, arm, seed, split, profile)
    if resume and (folder / (split + ".json")).exists():
        read_run(root, name, seed, split, profile)
        return
    if split == "confirm":
        proof = read_json(folder / "trained.json")
        if proof["weights"] != ref["weights"] or proof["data"] != ref["data"]:
            raise ValueError("Reference weights changed")
        level = proof["gray_level"]
    else:
        folder.mkdir(exist_ok=resume)
        cal = load_split(base, profile, "cal")
        # Grayscale PNG values are integers. A histogram avoids stacking 990 full-size frames.
        hist = torch.zeros(256, dtype=torch.long)
        for r in cal:
            if not r["labels"]:
                pixels = sample(base / "cal", r)["image"][0].long()
                hist += torch.bincount(pixels.flatten(), minlength=256)
        level = int(torch.searchsorted(hist.cumsum(0), (hist.sum() + 1) // 2))
        proof = {
            **read_json(raw / "trained.json"),
            "arm": name,
            "source_arm": arm,
            "gray_level": level,
        }
        write_json(folder / "trained.json", proof)
        write_json(folder / "thresholds.json", read_json(raw / "thresholds.json"))
    frozen = read_json(folder / "thresholds.json")
    if (
        frozen["thresholds"] != ref["thresholds"]
        or frozen["weights"] != proof["weights"]
    ):
        raise ValueError("Centering must use the unchanged reference threshold")
    model = build_model(config(profile, arm, seed, device, False))
    model.load_state_dict(
        torch.load(raw / "final.pth", map_location="cpu", weights_only=True)
    )
    model.eval()
    rows = load_split(base, profile, split)
    pred, p95 = predict(
        model, base, split, rows, seed, device, lambda image: center(image, level)
    )
    result, scenes = metrics(rows, pred, ref["thresholds"])
    write_json(folder / (split + "-scenes.json"), scenes)
    write_json(
        folder / (split + ".json"),
        {
            **proof,
            **result,
            "thresholds": ref["thresholds"],
            "split": split,
            "p95_ms": p95,
        },
    )


def run(root):
    seed = SEEDS[0]
    base = ROOT / ".cache/s3f/cpu"
    cal = load_split(base, "cpu", "cal")
    noise = [sample(base / "cal", r)["image"][0] for r in cal if not r["labels"]]
    level = torch.stack(noise).median().item()
    rows = load_split(base, "cpu", "tune")
    report = {"level": level, "calibration_noise_windows": len(noise), "results": {}}
    for name in ("flow", "rank"):
        ref, old = read_run(root, name, seed, "tune", "cpu")
        folder = run_dir(root, name, seed)
        if ref["weights"] != file_hash(folder / "final.pth") or ref[
            "data"
        ] != file_hash(base / "manifest.json"):
            raise ValueError("Inconsistent control")
        model = build_model(config("cpu", name, seed, "cpu", False))
        model.load_state_dict(
            torch.load(folder / "final.pth", map_location="cpu", weights_only=True)
        )
        model.eval()
        pred, _ = predict(
            model, base, "tune", rows, seed, "cpu", lambda image: center(image, level)
        )
        result, scenes = metrics(rows, pred, ref["thresholds"])
        result.update(
            weights=ref["weights"],
            thresholds=ref["thresholds"],
            delta_ci95=paired_interval([(old, scenes)]),
        )
        report["results"][name] = result
        print(
            name,
            result["f1"]["shift"]["Pd"],
            result["f1"]["FP_win"],
            result["f1"]["FP_obj"],
            flush=True,
        )
    write_json(root / "centering.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_root", type=Path)
    run(parser.parse_args().study_root)
