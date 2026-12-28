"""复核 2026-12-22 的六组正式训练，用已保存的预测分析波形、框误差和漏检。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from tools.lpi_common import NAMES
from tools.lpi_metrics import build_statistics, iou_xywh, matched_flags, select_thresholds
from tools.paired_bg.axis_report import AXIS
from tools.paired_bg.data import CACHE, REPOSITORY, file_hash, read_json
from tools.paired_bg.full import CFG, RUNS, SPEC, pooled_comparison
from tools.paired_bg.report import interval, score

BATCH = REPOSITORY / "runs/paired_bg_batches/full-20261213"
EVAL = RUNS / "test-78a32436ec1e/evaluations/20261222T075418.055936Z"
ARMS = ("raw", "frequency")
SEEDS = CFG["seed_pairs"]


def rescore(name):
    """仅在 CPU 上重算校准与盲测，不加载模型。"""
    points = read_json(EVAL / "thresholds.json")
    gt = {r["id"]: r["labels"] for r in read_json(CACHE / CFG["calibrate"] / "index.json")}
    with (EVAL / f"{name}-calibrate.jsonl").open() as f:
        preds = dict(json.loads(line) for line in f)
    assert list(preds) == list(gt)
    own = select_thresholds(build_statistics(gt, gt, preds))[0]
    assert own == points[name]
    rows = read_json(CACHE / CFG["blind"] / "index.json")
    common = points["raw-" + name.split("-")[1]]
    job = EVAL / f"{name}-blind.jsonl", rows, own["f1"]["threshold"], dict(own, f1=common["f1"])
    result = score(job, cluster_counts=True)
    result["common_f1"] = result.pop("f1")
    assert result == read_json(EVAL / f"{name}.json")["metrics"]
    print(name, "校准与盲测复算一致", flush=True)


def inspect_run(name, record):
    root = RUNS / record["source"]
    meta = read_json(root / "run.json")
    assert name == f"{meta['arm']}-{meta['seed']}"
    assert meta["protocol"] == file_hash(SPEC) and meta["data"] == file_hash(CACHE / "audit.json")
    for rel, digest in read_json(root / "source.json").items():
        assert file_hash(root / "snapshot" / rel) == digest, rel
    initial = file_hash(root / "initial.pth")
    assert initial == read_json(root / "initial.json")["sha256"]
    finished = read_json(root / "finished.json")
    assert record["best"] == finished["best_sha256"] == file_hash(root / "model_best.pth")
    assert record["prediction"] == file_hash(EVAL / f"{name}-blind.jsonl")
    log, = root.glob("segments/*/epochs.jsonl")
    epochs = [json.loads(line) for line in log.read_text().splitlines()]
    n = CFG["epochs"]
    assert finished["final_epoch"] == len(epochs) == n
    for e, row in enumerate(epochs, 1):
        assert (row["epoch"], row["step"]) == (e, e * CFG["steps_per_epoch"])
        assert np.isfinite(row["loss"])
    val = [r for r in epochs if "val" in r]
    assert [r["epoch"] for r in val] == list(range(CFG["period"], n + 1, CFG["period"]))
    best = max(val, key=lambda r: r["val"]["AP"])
    assert (best["epoch"], best["val"]["AP"]) == (finished["best_epoch"], finished["best"])
    summary = dict(id=meta["identity"], initial=initial, source_sha256=file_hash(root / "source.json"),
                   log_sha256=file_hash(log), final_sha256=file_hash(root / "model_final.pth"),
                   best_sha256=record["best"], steps=epochs[-1]["step"], epochs=n,
                   best_epoch=best["epoch"], best_val=best["val"], final_val=val[-1]["val"],
                   monitor={r["epoch"]: r["monitor"] for r in epochs if "monitor" in r},
                   calibrate_sha256=file_hash(EVAL / f"{name}-calibrate.jsonl"),
                   prediction_sha256=record["prediction"], summary_sha256=file_hash(EVAL / f"{name}.json"),
                   p95_ms=record["p95_ms"])
    return summary, [r["order"] for r in epochs], log.parent


def match_boxes(rows, name, metrics):
    """同一幅图每类最多一个真值。保留主工作点下按分数匹配的第一个合格框。"""
    primary = metrics["primary"]
    hits, mixed = {}, {}
    missed = {label: dict(common_hits=0, low_score=0, no_matched_box=0, only_other_class=0)
              for label in NAMES}
    blank_fp = duplicate = wrong_class = poor_overlap = 0
    with (EVAL / f"{name}-blind.jsonl").open() as f:
        for row, line in zip(rows, f, strict=True):
            image, preds = json.loads(line)
            assert image == row["id"]
            gt = row["labels"]
            selected = [p for p in preds if p["score"] >= primary["threshold"]]
            if not gt:
                blank_fp += len(selected)
                continue
            by_class = {t["category_id"]: t["bbox"] for t in gt}
            assert len(by_class) == len(gt)
            ordered, flags = matched_flags(selected, gt)
            for p, matched in zip(ordered, flags):
                cat = p["category_id"]
                if not matched:
                    overlap = iou_xywh(p["bbox"], list(by_class.values())) >= 0.5
                    if cat in by_class and overlap[list(by_class).index(cat)]:
                        duplicate += 1
                    elif overlap.any():
                        wrong_class += 1
                    else:
                        poor_overlap += 1
                    continue
                actual, target = p["bbox"], by_class[cat]
                x, y, w, h = np.subtract(actual, target)
                hits[image, cat] = (iou_xywh(actual, [target])[0],
                                    (abs(x) + abs(x + w)) / 2, (abs(y) + abs(y + h)) / 2)
            if row["noise"] == "mixed":
                mixed[row["scene_id"]] = [int(flags.sum()), len(gt)]
                boxes = [p["bbox"] for p in preds]
                for cat, box in by_class.items():
                    # 只检查实际保存的前 100 个候选框，不推测被模型淘汰的候选。
                    near = np.flatnonzero(iou_xywh(box, boxes) >= .5)
                    scores = [preds[i]["score"] for i in near if preds[i]["category_id"] == cat]
                    best = max(scores, default=-1)
                    c = missed[NAMES[cat-1]]
                    c["common_hits"] += int(best >= metrics["common_f1"]["threshold"])
                    if best < primary["threshold"]:
                        c["low_score" if scores else "no_matched_box"] += 1
                        c["only_other_class"] += int(not scores and len(near) > 0)
    assert len(hits) == primary["all"]["TP_obj"]
    assert sum(v[0] for v in mixed.values()) == primary["groups"]["mixed_-14"]["TP_obj"]
    assert sum(c["common_hits"] for c in missed.values()) == metrics["common_f1"]["groups"]["mixed_-14"]["TP_obj"]
    assert sum(c["low_score"] + c["no_matched_box"] for c in missed.values()) == primary["groups"]["mixed_-14"]["FN_obj"]
    fp = dict(blank=blank_fp, duplicate=duplicate, wrong_class=wrong_class, poor_overlap=poor_overlap)
    assert sum(fp.values()) == primary["all"]["FP_obj"]
    return hits, mixed, dict(fp=fp, mixed=missed)


def compare_targets(rows, ref, trial):
    """每个类别只在两臂都命中的同一目标上比较边界误差，另列两臂独有的命中数。"""
    result = {}
    for cat, label in enumerate(NAMES, 1):
        targets = {(r["id"], cat) for r in rows for t in r["labels"] if t["category_id"] == cat}
        mixed = {(r["id"], cat) for r in rows if r["noise"] == "mixed"} & targets
        common = sorted(targets & ref.keys() & trial.keys())
        per_arm = {}
        for arm, hits in zip(ARMS, (ref, trial)):
            iou, x, y = np.mean([hits[k] for k in common], axis=0)
            per_arm[arm] = dict(hits=len(hits.keys() & targets), mixed_hits=len(hits.keys() & mixed),
                                common_iou=iou, time_edge_px=x, frequency_edge_px=y)
        result[label] = dict(n=len(targets), n_mixed=len(mixed), n_common=len(common), **per_arm)
    return result


def acceptance(runs, comparison):
    """按研究方案 5、6.1 节逐项判定。"""
    spec = AXIS["checks"]
    main = dict(mean_f1=comparison["mean"] >= spec["min_f1"],
                positive_pairs=sum(d > 0 for d in comparison["delta_per_seed"]) >= 2,
                lower=comparison["pooled"]["ci95"][0] > spec["min_ci_lower"])
    costs = {}
    for seed in SEEDS:
        a, b = (runs[f"{arm}-{seed}"] for arm in ARMS)
        raw, freq = a["test"]["primary"], b["test"]["primary"]
        delta = {k: freq["groups"][k]["Pd"] - v["Pd"] for k, v in raw["groups"].items()}
        costs[seed] = dict(
            white=min(delta["white_6"], delta["white_-10"]) >= spec["min_white_pd_each"],
            shift=delta["shift"] >= spec["min_shift_pd"],
            mixed=delta["mixed_-14"] >= spec["min_mixed_pd"],
            windows=all(freq["families"][k]["FP_win"] - v["FP_win"] <= spec["max_extra_windows_per_family"]
                        for k, v in raw["families"].items()),
            ap=b["test"]["coco"]["all"]["AP"] - a["test"]["coco"]["all"]["AP"] >= spec["min_ap"],
            latency=b["p95_ms"] / a["p95_ms"] <= spec["max_p95_ratio"])
    return dict(main=main, costs=costs, passed=all(main.values()) and all(all(c.values()) for c in costs.values()))


def report():
    rows = read_json(CACHE / CFG["blind"] / "index.json")
    runs, records, geometry, errors = {}, {}, {}, {}
    monitors = {e: {} for e in CFG["monitor_epochs"]}
    mixed = {arm: [] for arm in ARMS}
    for seed in SEEDS:
        order, hits = {}, {}
        for arm in ARMS:
            name = f"{arm}-{seed}"
            record = read_json(EVAL / f"{name}.json")
            run, order[arm], segment = inspect_run(name, record)
            m = records[arm, seed] = record["metrics"]
            run["test"] = {k: m[k] for k in ("coco", "primary", "common_f1", "low_fa")}
            runs[name] = run
            for e, group in monitors.items():
                path = segment / f"monitor-{e}.json"
                monitor = read_json(path)
                assert monitor["prediction"] == file_hash(path.with_suffix(".jsonl"))
                group[arm, seed] = monitor["metrics"]
                assert run["monitor"][e]["f1"] == monitor["metrics"]["primary"]["all"]["F1"]
            hits[arm], counts, errors[name] = match_boxes(rows, name, m)
            mixed[arm].append(counts)
        assert order["raw"] == order["frequency"]
        assert runs[f"raw-{seed}"]["initial"] == runs[f"frequency-{seed}"]["initial"]
        geometry[seed] = compare_targets(rows, hits["raw"], hits["frequency"])
        print(seed, "初始权重、批序、最佳轮次与检出数核对一致", flush=True)
    comparison = pooled_comparison(records, "frequency")
    trajectory = {str(e): pooled_comparison(group, "frequency") for e, group in monitors.items()}
    assert comparison == read_json(EVAL / "comparison.json")
    assert trajectory == read_json(EVAL / "trajectory.json")
    status = read_json(BATCH / "status.json")
    assert status["status"] == "complete" and status["completed"] == [r["id"] for r in runs.values()]
    return dict(batch=str(BATCH.relative_to(REPOSITORY)), completed=status["updated"],
                evaluation=str(EVAL.relative_to(REPOSITORY)), protocol=file_hash(SPEC),
                data=file_hash(CACHE / "audit.json"), comparison=comparison, trajectory=trajectory,
                runs=runs, checks=acceptance(runs, comparison),
                exploratory=dict(paired_targets=geometry, errors=errors,
                                            mixed_pd=interval(mixed["raw"], mixed["frequency"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true", help="从十二份逐图预测重算阈值和全部盲测指标")
    parser.add_argument("--output", type=Path, help="另存复算结果，默认与归档核对")
    args = parser.parse_args()
    if args.rescore:
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(rescore, read_json(EVAL / "thresholds.json")))
    result = json.dumps(report(), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        assert json.loads(result) == read_json(SPEC.parent / "evidence/full.json")
        print("复算结果与归档一致")
