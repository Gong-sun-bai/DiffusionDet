"""事后机制分析。只读取独立确认的逐场景计数与背景图，不改变校准参数。"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from .axis import AXIS, destination
from .axis_report import paired_f1
from .data import CACHE, file_hash, load, read_json, write_json
from .model import K, center, energy_offset, pixels, profiles, smooth


def interaction(results, family):
    order = ("raw", "frequency", "time", "analytic")
    groups = [results[a]["clusters"][family] for a in order]
    if any(g.keys() != groups[0].keys() for g in groups):
        raise ValueError("背景单位不匹配")
    flags = np.array([[g[k][1] > 0 for k in sorted(g)] for g in groups], dtype=int)
    effects = np.array([1, -1, -1, 1]) @ flags
    rng = np.random.default_rng(2917)
    estimates = rng.choice(effects, (5000, len(effects))).mean(1)
    return dict(order=order, n=len(effects), events=flags.sum(1).tolist(),
                difference_in_differences=float(effects.mean()),
                ci95=np.quantile(estimates, [.025, .975]).tolist())


def diagnostics(out):
    path = out / "results.json"
    record = read_json(path)
    results = record["results"]
    offsets = defaultdict(list)
    folder = CACHE / "medium/confirm"
    for row in load(folder):
        if row["labels"]:
            continue
        means = profiles(pixels(folder / row["file_name"])[None])[:, :, 0] * K
        slow = smooth(means, 41)
        components = center(torch.stack([slow[:, 0], means[:, 1] - slow[:, 1]], 1))
        lift = -float(energy_offset(components)) * 66 / 255
        offsets[row["noise"]].append(lift)
    by_family = {
        family: dict(**interaction(results, family),
                     added_db_quantiles_05_50_95=np.quantile(lifts, [.05, .5, .95]).tolist())
        for family, lifts in offsets.items()
    }
    errors = {}
    for arm, res in results.items():
        signal = res["clusters"]["signal"]
        fp = sum(s[1] for s in signal.values())
        errors[arm] = dict(fp_on_signal=fp, fp_on_blank=res["primary"]["all"]["FP_obj"] - fp)
    return dict(post_hoc=True, source_sha256=file_hash(path), by_family=by_family, errors=errors,
                frequency_minus_raw=paired_f1(results["raw"]["clusters"], results["frequency"]["clusters"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    out, = (destination(args.study) / AXIS["primary_detector"] / "evaluations").iterdir()
    result = diagnostics(out)
    write_json(out / "diagnostics.json", result)
    print(result)
