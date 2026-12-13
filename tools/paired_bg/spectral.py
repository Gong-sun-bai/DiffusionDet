"""频率单轴及按列收缩。参数冻结后在新场景上独立比较。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import re

import numpy as np
import torch

from tools.lpi_common import git_state
from tools.lpi_train import check_environment
from .axis import timings
from .axis_report import compute, paired_f1, verify
from .data import (BASE, SHIFT, CACHE, CONFIG, FAMILIES, file_hash, generate, load, load_config,
                   plan_jobs, read_json, version, write_json)
from .model import K, PROTOCOL, center, profiles, smooth, energy_offset
from .run import RUNS, detector, predict, snapshot

SPEC = PROTOCOL.with_name("spectral-protocol.json")
CONFIGURATION = read_json(SPEC)
BASE_DIR = CACHE / "replication"


def prepare(workers):
    p = CONFIGURATION
    cfg = load_config(CONFIG)
    cfg["seed"] = p["seed"]
    families = (*FAMILIES, "mixed")
    for split in cfg["splits"].values():
        split.update(scenes=0, negatives=0)
    n, b = p["n"], p["per_family"]
    cfg["splits"]["train"].update(scenes=n, negatives=b * len(families))
    folder = BASE_DIR / "confirm"
    folder.mkdir(parents=True, exist_ok=False)
    tasks = []
    for i, job in enumerate(plan_jobs(cfg)):
        views = BASE + SHIFT + (("mixed", -14),) if i < n else [(families[(i-n)//b], None)]
        tasks.append((cfg, dict(job, scene_id=f"spectral-{i:06d}", offset=10*i+1, views=views)))
    make = partial(generate, folder=folder, split="confirm")
    rows, fps = [], set()
    with ProcessPoolExecutor(workers) as pool:
        for group, fp in pool.map(make, tasks):
            if fp and fp in fps:
                raise ValueError("重复场景")
            fps.add(fp)
            rows.extend(group)
    write_json(folder / "index.json", rows)
    meta = dict(index=file_hash(folder / "index.json"), images=len(rows),
                empty=sum(not r["labels"] for r in rows), objects=sum(len(r["labels"]) for r in rows))
    write_json(BASE_DIR / "manifest.json", dict(version=version(), seed=cfg["seed"],
               protocol=file_hash(SPEC), script=file_hash(__file__), splits={"confirm": meta}))
    print(meta)


def conditional(x):
    means = profiles(x)[:, :, 0] * K
    f = center(smooth(means[:, :1], 41))
    normalized = torch.exp((f + energy_offset(f)[:, None, None]) / K)
    q = means[:, 1:, :]
    deviation = (q - q.median(-1, keepdim=True).values) / K
    weight = torch.where(deviation > 3*np.log(10)/10, torch.exp(-deviation), 1.)
    background = 1 + weight * (normalized.transpose(1, 2) - 1)
    return (x - K * background.log()).round().clamp(0, 255)


def destination(study):
    if not re.fullmatch(r"spectral-test-\d{3}", study):
        raise ValueError("使用新的 spectral-test-三位编号")
    return RUNS / f"{study}__spectral"


def run(study):
    env = check_environment()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    p = CONFIGURATION
    model, info = detector(p["primary_detector"])
    meta = read_json(BASE_DIR / "manifest.json")
    if meta["protocol"] != file_hash(SPEC) or meta["script"] != file_hash(__file__):
        raise ValueError("复验协议或生成代码发生变化")
    root = destination(study)
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    write_json(root / "start.json", dict(git=git_state(), environment=env, data=meta, detector=info))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = root / "evaluations" / stamp
    out.mkdir(parents=True)
    rows = load(BASE_DIR / "confirm")
    times = {}
    for arm in p["arms"]:
        torch.cuda.reset_peak_memory_stats()
        _, ms = predict(model, None, arm, rows, BASE_DIR / "confirm", out / f"{arm}-confirm.jsonl",
                        None, transform=conditional if arm == "conditional" else None)
        times[arm] = timings(ms)
        print(arm, times[arm], flush=True)
    write_json(out / "timing.json", times)
    write_json(out / "hashes.json", {f.name: file_hash(f) for f in out.iterdir() if f.is_file()})


def report(study, workers):
    root = destination(study)
    out, = (root / "evaluations").iterdir()
    hashes = verify(out)
    p = CONFIGURATION
    start = read_json(root / "start.json")
    if start["data"]["protocol"] != file_hash(SPEC):
        raise ValueError("阈值或实验定义发生变化")
    thresholds = {"raw": {"f1": {"threshold": p["threshold"]}, "low_fa": {"threshold": None}}}
    res = compute(out, load(BASE_DIR / "confirm"), p["arms"], thresholds, workers)
    a, b, c = (res[k] for k in p["arms"])
    u, v, w = (k["primary"] for k in (a, b, c))
    main = paired_f1(a["clusters"], b["clusters"], comparisons=2)
    extra = paired_f1(b["clusters"], c["clusters"], comparisons=2)
    gains = {k: v["groups"][k]["Pd"] - t["Pd"] for k, t in u["groups"].items()}
    primary = dict(f1=main["delta"] >= .02, lower=main["ci_bonferroni"][0] > 0,
                   shift=gains["shift"] >= -.01, mixed=gains["mixed_-14"] >= -.02,
                   white=min(gains["white_6"], gains["white_-10"]) >= -.01,
                   ap=b["coco"]["all"]["AP"] - a["coco"]["all"]["AP"] >= -.005,
                   windows=all(v["families"][f]["FP_win"] - s["FP_win"] <= 1 for f,s in u["families"].items()),
                   latency=b["p95_ms"] / a["p95_ms"] <= 1.15)
    secondary = dict(lower=extra["ci_bonferroni"][0] > 0,
                     mixed=w["groups"]["mixed_-14"]["Pd"] >= v["groups"]["mixed_-14"]["Pd"],
                     windows=w["families"]["mixed"]["FP_win"] <= v["families"]["mixed"]["FP_win"])
    decision = dict(primary=primary, secondary=secondary, frequency_minus_raw=main,
                    conditional_minus_frequency=extra, pd_deltas=gains)
    write_json(out / "results.json", dict(study=study, detector=start["detector"], data=start["data"],
               evaluation=out.name, results=res, hashes=hashes, decision=decision))
    write_json(root / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "report"])
    parser.add_argument("--study")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.workers)
    elif args.command == "run":
        run(args.study)
    else:
        report(args.study, args.workers)
