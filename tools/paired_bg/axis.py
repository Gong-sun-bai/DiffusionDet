"""双轴校正复验。只从原图校准，所有比较条件使用同一阈值。"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import time

import numpy as np
import torch

from tools.lpi_common import git_state
from tools.lpi_metrics import build_statistics, select_thresholds
from tools.lpi_train import check_environment
from .data import CACHE, read_json, write_json, file_hash, load
from .model import PROTOCOL, pixels
from .run import RUNS, detector, predict, snapshot

PROTOCOL_FILE = PROTOCOL.with_name("axis-protocol.json")
AXIS = read_json(PROTOCOL_FILE)


def destination(study):
    if not re.fullmatch(r"axis-test-\d{3}", study):
        raise ValueError("使用新的 axis-test-三位编号")
    return RUNS / f"{study}__axis"


def calibrate(model, folder, out):
    cal = load(folder)
    raw, _ = predict(model, None, "raw", cal, folder, out / "raw-cal.jsonl", None)
    gt = {r["id"]: r["labels"] for r in cal}
    thresholds = select_thresholds(build_statistics(gt, gt, raw))[0]
    white_level = float(np.median([pixels(folder / r["file_name"]).median().item()
                                   for r in cal if not r["labels"]]))
    write_json(out / "thresholds.json", {"raw": thresholds, "white_level": white_level})
    print("cal", thresholds["f1"]["threshold"], flush=True)
    return white_level


def timings(ms):
    return dict(p50_ms=float(np.median(ms[30:])), p95_ms=float(np.percentile(ms[30:], 95)),
                peak_bytes=torch.cuda.max_memory_allocated())


def run(study, transfer):
    env = check_environment()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    name = AXIS["transfer_detector" if transfer else "primary_detector"]
    model, info = detector(name)
    root = destination(study) / name
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    stage = AXIS["stage"]
    base = CACHE / stage
    write_json(root / "data.json", read_json(base / "manifest.json"))
    write_json(root / "start.json", dict(git=git_state(), environment=env,
                                         protocol=file_hash(PROTOCOL_FILE), stage=stage, study=study))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = root / "evaluations" / stamp
    out.mkdir(parents=True)
    started = time.monotonic()
    write_json(out / "detector.json", dict(**info, split="confirm", stage=stage))
    white_level = calibrate(model, base / "cal", out)
    rows = load(base / "confirm")
    times = {}
    for arm in AXIS["arms"][:2] if transfer else AXIS["arms"]:
        torch.cuda.reset_peak_memory_stats()
        _, ms = predict(model, None, arm, rows, base / "confirm", out / f"{arm}-confirm.jsonl", white_level)
        times[arm] = timings(ms)
        print(name, arm, times[arm], flush=True)
    write_json(out / "timing.json", times)
    write_json(out / "hashes.json", {p.name: file_hash(p) for p in out.iterdir() if p.is_file()})
    write_json(root / "finished.json", {"seconds": time.monotonic() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    run(args.study, args.transfer)
