"""冻结工作点的场景配对比较。不同训练种子共享同一组重抽样场景。"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from tools.lpi_metrics import build_statistics, coco_metrics, counts, false_alarm
from tools.lpi_common import NAMES
from .data import BASE, CACHE, SHIFT, SIZES, file_hash, load, read_json, write_json
from .model import PLAN, PROTOCOL
from .run import arms, run_root


def groups(rows):
    labels, background, scenes = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        i = r["id"]
        if not r["labels"]:
            background[r["noise"]].append(i)
            continue
        pair = (r["noise"], r["snr_db"])
        labels[f"{pair[0]}_{pair[1]}"].append(i)
        if pair in SHIFT:
            labels["shift"].append(i)
            labels["overlap" if r["overlap"] >= .2 else "separate"].append(i)
            scenes[r["scene_id"]].append(i)
    return labels, background, scenes


def point(stats, threshold, labels, background):
    def measure(ids):
        result = counts(stats, ids, threshold)
        n = result["TP_obj"] + result["FP_obj"]
        result["precision"] = result["TP_obj"] / n if n else None
        return result
    return dict(threshold=threshold, all=measure(stats), noise=false_alarm(stats, stats, threshold),
                groups={k: measure(v) for k, v in labels.items()},
                families={k: false_alarm(stats, v, threshold) for k, v in background.items()})


def score(task, *, cluster_counts=False):
    path, rows, threshold, own = task
    gt = {r["id"]: r["labels"] for r in rows}
    with path.open() as f:
        pred = dict(json.loads(line) for line in f)
    if list(pred) != list(gt):
        raise ValueError(f"逐图预测不完整或顺序不符 {path}")
    stats = build_statistics(gt, gt, pred)
    labels, background, scenes = groups(rows)
    coco = dict(images=[{"id": i} for i in gt], annotations=[a for r in rows for a in r["labels"]],
                categories=[dict(id=i, name=name) for i, name in enumerate(NAMES, 1)])
    result = dict(coco=coco_metrics(coco, pred, list(gt)),
                  primary=point(stats, threshold, labels, background),
                  classes={name: counts(stats, labels["shift"], threshold, k)
                           for k, name in enumerate(NAMES, 1)})
    for key in ("f1", "low_fa"):
        t = own[key]["threshold"]
        result[key] = point(stats, t, labels, background) if t is not None else None
    paired = {}
    for scene, ids in scenes.items():
        row = counts(stats, ids, threshold)
        paired[scene] = [row["TP_obj"], row["N_obj"]]
    result["scenes"] = paired
    if cluster_counts:
        units = defaultdict(lambda: defaultdict(list))
        for r in rows:
            group = "signal" if r["labels"] else r["noise"]
            units[group][r["scene_id"]].append(r["id"])
        result["clusters"] = {}
        for group, scenes in units.items():
            result["clusters"][group] = {}
            for scene, ids in scenes.items():
                c = counts(stats, ids, threshold)
                result["clusters"][group][scene] = [c["TP_obj"], c["FP_obj"], c["N_obj"]]
    return result


def interval(refs, trials):
    """返回目标加权差和双侧区间。重采样保留场景内所有分量、视图及配对关系。"""
    ids = sorted(refs[0])
    rows = []
    for ref, trial in zip(refs, trials, strict=True):
        if sorted(ref) != ids or sorted(trial) != ids or any(ref[i][1] != trial[i][1] for i in ids):
            raise ValueError("两组场景或分母不同")
        rows.append([[trial[i][0] - ref[i][0], ref[i][1]] for i in ids])
    cfg = PLAN["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    x = np.asarray(rows).sum(0)
    samples = x[rng.integers(len(ids), size=(cfg["samples"], len(ids)))].sum(1)
    ratios = samples[:, 0] / samples[:, 1]
    return dict(delta=float(x[:, 0].sum() / x[:, 1].sum()),
                ci95=np.quantile(ratios, [.025, .975]).tolist(),
                ci_bonferroni=np.quantile(ratios, [.025/3, 1-.025/3]).tolist())


def compare(results, stage):
    sets = defaultdict(list)
    for arm, seed, name in arms(stage):
        sets[arm].append(results[name])
    trials = sets["twin"]
    contrasts = {}
    for arm, refs in sets.items():
        if arm == "twin":
            continue
        if len(refs) == 1:
            refs = refs * len(trials)
        contrasts[arm] = interval([r["scenes"] for r in refs], [r["scenes"] for r in trials])
    ref = results["raw"]
    cfg = PLAN["checks"]

    def mean_delta(fn):
        return float(np.mean([fn(r) - fn(ref) for r in trials]))

    def pd(r, group):
        return r["primary"]["groups"][group]["Pd"]

    blanks = ref["primary"]["families"]
    delta = dict(shift=contrasts["raw"]["delta"],
                 min_white=min(mean_delta(lambda r: pd(r, f"{f}_{s}")) for f, s in BASE),
                 ap=mean_delta(lambda r: r["coco"]["all"]["AP"]),
                 extra_windows=max(t["primary"]["families"][f]["FP_win"] - blanks[f]["FP_win"]
                                   for f in blanks for t in trials),
                 p95_ratio=1 + mean_delta(lambda r: r["p95_ms"]) / ref["p95_ms"])
    checks = dict(shift=delta["shift"] >= cfg["min_shift"],
                  white=delta["min_white"] >= cfg["min_white_each"],
                  ap=delta["ap"] >= cfg["min_ap"],
                  windows=delta["extra_windows"] <= cfg["max_extra_windows_per_family"],
                  cost=delta["p95_ratio"] <= cfg["max_p95_ratio"])
    if stage != "short":
        checks.update(seeds=sum(pd(r, "shift") > pd(ref, "shift") for r in trials) >= 2,
                      ci=contrasts["raw"]["ci95"][0] > 0, analytic=contrasts["analytic"]["delta"] > 0)
    return dict(checks=checks, differences=delta, twin_minus=contrasts,
                advance=all(checks.values()) and stage != "full")


def summarize(root, stage, out, workers):
    info = read_json(out / "detector.json")
    hashes = read_json(out / "hashes.json")
    if any(file_hash(out / p) != h for p, h in hashes.items()):
        raise ValueError("评价文件有变动")
    thresholds = read_json(out / "thresholds.json")
    times = read_json(out / "timing.json")
    split = info["split"]
    rows = load(CACHE / stage / split)
    names = [name for _, _, name in arms(stage)]
    tasks = [(out / f"{k}-{split}.jsonl", rows, thresholds["raw"]["f1"]["threshold"],
              thresholds[k]) for k in names]
    with ProcessPoolExecutor(workers) as pool:
        results = {k: {**v, **times[k]} for k, v in zip(names, pool.map(score, tasks))}
    for name, v in results.items():
        print(name, v["coco"]["all"]["AP"], v["primary"]["groups"]["shift"]["Pd"],
              v["primary"]["noise"]["FP_win"], flush=True)
    record = dict(**compare(results, stage), stage=stage, detector=info, evaluation=out.name,
                  hashes=hashes, results=results, protocol=file_hash(PROTOCOL),
                  data=read_json(root / "data.json"), source=file_hash(root / "source.json"),
                  analysis=file_hash(__file__), study=read_json(root / "start.json")["study"])
    print(info["experiment"], record["checks"], record["differences"], flush=True)
    write_json(out / "results.json", record)
    return record


def report(study, stage, workers):
    root = run_root(study) / stage
    if (not (root / "finished.json").is_file()
            or read_json(root / "start.json")["protocol"] != file_hash(PROTOCOL)
            or read_json(root / "data.json") != read_json(CACHE / stage / "manifest.json")):
        raise ValueError("运行未完成或方案及数据不匹配")
    for out in sorted((root / "evaluations").iterdir()):
        record = summarize(root, stage, out, workers)
        if record["detector"]["experiment"] == PLAN["detector"]:
            write_json(root / "decision.json", {k: record[k] for k in
                       ("study", "stage", "protocol", "checks", "differences", "twin_minus", "advance")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=SIZES)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    report(args.study, args.stage, args.workers)
