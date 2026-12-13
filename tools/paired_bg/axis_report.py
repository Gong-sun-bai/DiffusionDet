"""按场景、背景来源配对，保留分组计数和可复算的 F1 差。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .axis import AXIS, PROTOCOL_FILE, destination
from .data import BASE, CACHE, file_hash, load, read_json, write_json
from .model import PLAN
from .report import interval, score


def f1(counts):
    tp, fp, gt = counts.T
    return 2 * tp / (gt + tp + fp)


def paired_f1(ref, trial, *, comparisons=3):
    """场景内的七个观测整体抽取，四种空窗分别重抽，所有比较臂使用同一组索引。"""
    cfg = PLAN["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    if ref.keys() != trial.keys():
        raise ValueError("分层不匹配")
    draws = np.zeros((cfg["samples"], 6), dtype=np.int64)
    totals = np.zeros(6, dtype=np.int64)
    for key in sorted(ref):
        a, b = ref[key], trial[key]
        if a.keys() != b.keys() or any(a[i][2] != b[i][2] for i in a):
            raise ValueError("分层样本不匹配")
        x = np.asarray([a[i] + b[i] for i in sorted(a)])
        totals += x.sum(axis=0)
        indices = rng.integers(len(x), size=(len(draws), len(x)))
        draws += x[indices].sum(axis=1)
    diff = f1(draws[:, 3:]) - f1(draws[:, :3])
    return dict(delta=float(f1(totals[3:]) - f1(totals[:3])),
                ci95=np.quantile(diff, [.025, .975]).tolist(),
                ci_bonferroni=np.quantile(diff, [.025 / comparisons, 1 - .025 / comparisons]).tolist())


def decision(results):
    ref, trial = results["raw"], results["analytic"]
    a, b = ref["primary"], trial["primary"]
    contrast = {name: paired_f1(r["clusters"], trial["clusters"])
                for name, r in results.items() if name != "analytic"}
    pd = interval([ref["scenes"]], [trial["scenes"]])
    spec = AXIS["checks"]
    gains = {k: b["groups"][k]["Pd"] - v["Pd"] for k, v in a["groups"].items()}
    checks = {
        "F1": contrast["raw"]["delta"] >= spec["min_f1"],
        "lower": contrast["raw"]["ci95"][0] > spec["min_ci_lower"],
        "shift": pd["delta"] >= spec["min_shift_pd"],
        "mixed": gains["mixed_-14"] >= spec["min_mixed_pd"],
        "white": min(gains[f"{f}_{s}"] for f, s in BASE) >= spec["min_white_pd_each"],
        "AP": trial["coco"]["all"]["AP"] - ref["coco"]["all"]["AP"] >= spec["min_ap"],
        "windows": all(b["families"][f]["FP_win"] - v["FP_win"] <= spec["max_extra_windows_per_family"]
                       for f, v in a["families"].items()),
        "latency": trial["p95_ms"] / ref["p95_ms"] <= spec["max_p95_ratio"],
    }
    return dict(passed=all(checks.values()), checks=checks, f1_contrasts=contrast,
                shift_pd=pd, pd_deltas=gains)


def arm_points(thresholds, arm):
    return thresholds[arm] if arm in thresholds else thresholds["raw"]


def compute(out, rows, names, thresholds, workers, threshold=None):
    if threshold is None:
        threshold = thresholds["raw"]["f1"]["threshold"]
    jobs = [(out / f"{arm}-confirm.jsonl", rows, threshold, arm_points(thresholds, arm))
            for arm in names]
    timing = read_json(out / "timing.json")
    with ProcessPoolExecutor(workers) as pool:
        measured = pool.map(partial(score, cluster_counts=True), jobs)
        results = {name: {**record, **timing[name]} for name, record in zip(names, measured)}
    for name, record in results.items():
        primary = record["primary"]
        print(name, "AP", record["coco"]["all"]["AP"], "F1", primary["all"]["F1"],
              "Pd4", primary["groups"]["shift"]["Pd"], "mixed", primary["groups"]["mixed_-14"]["Pd"],
              "windows", primary["noise"]["FP_win"], flush=True)
    return results


def verify(out):
    hashes = read_json(out / "hashes.json")
    if any(file_hash(out / p) != h for p, h in hashes.items()):
        raise ValueError("评价文件校验失败")
    return hashes


def report(study, identity, workers):
    root = destination(study) / identity
    start = read_json(root / "start.json")
    meta = read_json(root / "data.json")
    base = CACHE / AXIS["stage"]
    if start["protocol"] != file_hash(PROTOCOL_FILE) or meta != read_json(base / "manifest.json"):
        raise ValueError("方案或数据不符")
    out, = (root / "evaluations").iterdir()
    hashes = verify(out)
    info = read_json(out / "detector.json")
    names = AXIS["arms"] if identity == AXIS["primary_detector"] else AXIS["arms"][:2]
    results = compute(out, load(base / "confirm"), names, read_json(out / "thresholds.json"), workers)
    decision_record = decision(results)
    record = dict(study=study, evaluation=out.name, detector=info, hashes=hashes,
                  protocol=start["protocol"], analysis=file_hash(__file__),
                  scorer=file_hash(Path(__file__).with_name("report.py")),
                  data=meta, source=file_hash(root / "source.json"), results=results, **decision_record)
    print(identity, decision_record, flush=True)
    write_json(out / "results.json", record)
    write_json(root / "decision.json", decision_record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    report(args.study, AXIS["transfer_detector" if args.transfer else "primary_detector"], args.workers)
