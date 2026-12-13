"""在另一骨干上重复单轴比较，共用复验场景和该骨干既有工作点。"""
import argparse
from datetime import datetime, timezone
import re

import torch

from tools.lpi_common import git_state
from tools.lpi_train import check_environment
from .axis import timings
from .axis_report import compute, paired_f1, verify
from .data import file_hash, load, read_json, write_json
from .run import RUNS, detector, predict, snapshot
from .spectral import BASE_DIR, SPEC

TRANSFER = SPEC.with_name("transfer-protocol.json")


def run(study):
    if not re.fullmatch(r"transfer-test-\d{3}", study):
        raise ValueError("使用新的 transfer-test-三位编号")
    env = check_environment()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = read_json(TRANSFER)
    model, info = detector(cfg["detector"])
    folder = BASE_DIR / "confirm"
    rows = load(folder)
    root = RUNS / f"{study}__transfer"
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    meta = dict(study=study, detector=info, protocol=file_hash(TRANSFER),
                data=read_json(BASE_DIR / "manifest.json"))
    write_json(root / "start.json", dict(**meta, git=git_state(), environment=env))
    out = root / "evaluations" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    times = {}
    for arm in cfg["arms"]:
        torch.cuda.reset_peak_memory_stats()
        _, ms = predict(model, None, arm, rows, folder, out / f"{arm}-confirm.jsonl", None)
        times[arm] = timings(ms)
        print(arm, times[arm], flush=True)
    write_json(out / "timing.json", times)
    write_json(out / "hashes.json", {p.name: file_hash(p) for p in out.iterdir()})
    thresholds = {"raw": {"f1": {"threshold": cfg["threshold"]}, "low_fa": {"threshold": None}}}
    results = compute(out, rows, cfg["arms"], thresholds, 2)
    delta = paired_f1(*(results[arm]["clusters"] for arm in cfg["arms"]), comparisons=1)
    write_json(out / "results.json", dict(**meta, evaluation=out.name, hashes=verify(out),
               results=results, difference=delta, transfer=delta["ci95"][0] > 0))
    print(delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    run(parser.parse_args().study)
