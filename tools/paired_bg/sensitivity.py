"""在已冻结的单轴复验预测上检查阈值敏感性和各档检出率差。"""
import argparse
import json

from tools.lpi_metrics import build_statistics, counts, false_alarm
from .axis_report import verify
from .data import file_hash, load, read_json, write_json
from .report import groups, interval
from .spectral import BASE_DIR, destination


def sensitivity(out):
    verify(out)
    record = read_json(out / "results.json")
    t = record["results"]["raw"]["primary"]["threshold"]
    rows = load(BASE_DIR / "confirm")
    gt = {r["id"]: r["labels"] for r in rows}
    labels, _, _ = groups(rows)
    signal = [i for i in gt if gt[i]]
    arms, pairs = {}, {}
    for arm in ("raw", "frequency"):
        with (out / f"{arm}-confirm.jsonl").open() as stream:
            pred = dict(json.loads(line) for line in stream)
        stats = build_statistics(gt, gt, pred)
        arms[arm] = {}
        for threshold in [round(t-.10, 2), t, round(t+.10, 2)]:
            arms[arm][str(threshold)] = dict(all=counts(stats, gt, threshold),
                                               signal=counts(stats, signal, threshold),
                                               noise=false_alarm(stats, gt, threshold))
        pairs[arm] = {}
        for name, ids in labels.items():
            if name in ("shift", "overlap", "separate"):
                continue
            scenes = {}
            for i in ids:
                c = counts(stats, [i], t)
                scenes[str(i)] = [c["TP_obj"], c["N_obj"]]
            pairs[arm][name] = scenes
    # 每档每个信号场景恰有一张图。分档区间描述精度，不用于筛选。
    effects = {}
    for k, a in pairs["raw"].items():
        effect = interval([a], [pairs["frequency"][k]])
        effects[k] = {m: effect[m] for m in ("delta", "ci95")}
    return dict(source=file_hash(out / "results.json"), exploratory=True,
                points=arms, pd_effects=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    out, = (destination(args.study) / "evaluations").iterdir()
    result = sensitivity(out)
    write_json(out / "sensitivity.json", result)
    print(result["pd_effects"])
