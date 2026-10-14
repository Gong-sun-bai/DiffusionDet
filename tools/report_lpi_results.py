#!/usr/bin/env python3
"""核验六个固定历史评价，并生成论文表格与图；不训练、不推理、不改写 runs/。

默认读取输出目录的 comparison.json；--collect 流式核验原始预测后重新汇总。
历史实现指纹取自评价产物，不能把历史预测改标为当前源码生成。
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs/reports/lpi-six-models-20261013"
sys.path.insert(0, str(ROOT))
SPECS = [
    ("lpi-000", "R50", "runs/lpi", "20261013T122945.872146Z", 12, 660000),
    ("lpi-001", "RepViT", "runs/lpi", "20260928T063256.875998Z", 16, 495000),
    ("lpi-002", "MobileNetV4", "runs/lpi", "20260928T073309.460774Z", 24, 330000),
    ("yolo-lpi-001", "YOLO26n", "runs/yolo/lpi", "20260930T104451.123523Z", 72, 200),
    ("yolo-lpi-002", "YOLO11n", "runs/yolo/lpi", "20260928T080857.251857Z", 80, 200),
    ("yolo-lpi-003", "YOLOv8n", "runs/yolo/lpi", "20260928T083352.306229Z", 96, 200),
]
CLASSES = ["LFM", "NLFM", "BPSK", "BFSK", "Frank"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)


def collect(output):
    from tools.lpi_common import CONFIGS, PROTOCOL, digest, resolved_config
    from scipy.stats import beta

    annotations = {
        s: read(ROOT / "LPI_COCO/annotations" / f"instances_{s}.json") for s in ("val", "test")
    }
    summary = {
        "date": "2026-10-13",
        "schema_version": 1,
        "scale": "AP/Pd/Pfa/Precision/F1 in [0,1]; delta_pp in percentage points",
        "audit_scope": "Streaming prediction hashes, exact image coverage, prediction validity, raw background counts, frozen thresholds, identities, source archive hashes and metric arithmetic. Existing TP matching/AP are not recomputed.",
        "models": [],
    }
    for id_, label, parent, stamp, batch, steps in SPECS:
        matches = list((ROOT / parent).glob(id_ + "__*"))
        require(len(matches) == 1, f"{id_}: ambiguous run")
        run = matches[0]
        ev = run / "evaluations" / stamp
        evaluation, metrics, thresholds = (
            read(ev / n) for n in ("evaluation.json", "report/metrics.json", "thresholds.json")
        )
        require(
            evaluation["status"] == "completed" and evaluation["experiment_id"] == id_,
            id_ + ": evaluation status",
        )
        weights = run / ("weights/best.pt" if id_.startswith("yolo") else "model_best.pth")
        require(Path(evaluation["weights"]) == weights, id_ + ": wrong weights")
        require(
            thresholds == read(ev / "report/thresholds.json"), id_ + ": threshold copy mismatch"
        )
        require(
            metrics["thresholds_sha256"] == sha(ev / "thresholds.json"), id_ + ": threshold hash"
        )
        require(thresholds["calibration_split"] == "val", id_ + ": calibration split")
        require(metrics["identity"]["split"] == "test", id_ + ": report split")
        grid_best = max(thresholds["f1_grid"], key=lambda x: (x["F1"], x["threshold"]))
        require(
            grid_best == thresholds["operating_points"]["f1"]["validation_counts"],
            id_ + ": F1 selection",
        )
        preflight = read(run / "lpi_preflight.json")
        snap = preflight["source_snapshot"]
        snapshot_dir = Path(snap["directory"])
        source = read(snapshot_dir / "source.json")
        require(
            sha(snapshot_dir / "source.tar.gz")
            == source["archive_sha256"]
            == snap["archive_sha256"],
            id_ + ": source archive hash",
        )
        require(
            digest(source["files"]) == source["tree_sha256"] == snap["tree_sha256"],
            id_ + ": source tree hash",
        )
        weights_hash = sha(weights)
        config_hash = digest(resolved_config(CONFIGS[id_]))
        dataset_hash = sha(ROOT / "LPI_COCO/dataset_manifest.json")
        bundles = {}
        for split, n in [("val", 9900), ("test", 49500)]:
            bundle = ev / split
            manifest = read(bundle / "manifest.json")
            # 对已完成评价核验记录内部的一致性；当前注释/重构会改变实现指纹。
            # 这里不调用 prediction_identity，也不修改训练/复用入口的严格检查。
            identity = manifest["identity"]
            require(manifest["status"] == "completed", id_ + ": incomplete prediction")
            expected = {
                "config_sha256": config_hash,
                "weights_sha256": weights_hash,
                "dataset_manifest_sha256": dataset_hash,
                "split": split,
                "protocol": PROTOCOL,
                "annotations_sha256": sha(
                    ROOT / "LPI_COCO/annotations" / f"instances_{split}.json"
                ),
            }
            require(
                all(identity.get(key) == value for key, value in expected.items()),
                id_ + ": input identity differs",
            )
            require(
                len(identity["implementation_sha256"]) == 64,
                id_ + ": missing historical implementation hash",
            )
            require(
                (thresholds["identity"] if split == "val" else metrics["identity"]) == identity,
                id_ + ": report identity differs",
            )
            images = {im["id"]: im for im in annotations[split]["images"]}
            seen, count, h = set(), 0, hashlib.sha256()
            noise_maxima = []
            with (bundle / "predictions.jsonl").open("rb") as f:
                for line in f:
                    h.update(line)
                    row = json.loads(line)
                    i, detections = row["image_id"], row["detections"]
                    require(i in images and i not in seen, id_ + ": duplicate/unknown image")
                    seen.add(i)
                    require(len(detections) <= 100, id_ + ": max_det")
                    for d in detections:
                        require(
                            d["category_id"] in range(1, 6)
                            and math.isfinite(d["score"])
                            and 0 <= d["score"] <= 1,
                            id_ + ": invalid class/score",
                        )
                        b = d["bbox"]
                        require(
                            len(b) == 4 and all(math.isfinite(v) for v in b) and min(b[2:]) >= 0,
                            id_ + ": invalid bbox",
                        )
                    count += len(detections)
                    if images[i]["snr_db"] is None:
                        noise_maxima.append(
                            max((d["score"] for d in detections), default=-math.inf)
                        )
            require(
                seen == set(images) and len(seen) == manifest["image_count"] == n,
                id_ + ": incomplete coverage",
            )
            require(h.hexdigest() == manifest["predictions_sha256"], id_ + ": prediction hash")
            require(count == manifest["prediction_count"], id_ + ": prediction count")
            require(
                hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest()
                == manifest["image_ids_sha256"],
                id_ + ": IDs hash",
            )
            if split == "val":
                require(
                    h.hexdigest() == thresholds["validation_predictions_sha256"],
                    id_ + ": calibration predictions",
                )
                maximum = max(noise_maxima)
                low = math.nextafter(maximum, math.inf) if math.isfinite(maximum) else 0.0
                require(
                    low == thresholds["operating_points"]["low_fa"]["threshold"],
                    id_ + ": low_fa selection",
                )
            for op, point in thresholds["operating_points"].items():
                fa = (
                    metrics["background"][op]
                    if split == "test"
                    else point["validation_false_alarm"]
                )
                k = sum(v >= point["threshold"] for v in noise_maxima)
                total = len(noise_maxima)
                upper = (
                    -math.expm1(math.log(0.05) / total)
                    if k == 0
                    else float(beta.ppf(0.95, k + 1, total - k))
                )
                require(
                    (k, total - k, total) == (fa["FP_win"], fa["TN_win"], fa["N_noise"]),
                    id_ + ": background counts",
                )
                require(
                    equal(fa["Pfa"], k / total) and equal(fa["Pfa_upper95"], upper),
                    id_ + ": background rates",
                )
            bundles[split] = manifest
            print(
                f"{id_} {split}: {n} images / {count} predictions; hashes and background passed",
                flush=True,
            )
        require(
            bundles["val"]["identity"]["implementation_sha256"]
            == bundles["test"]["identity"]["implementation_sha256"],
            id_ + ": val/test implementation differs",
        )
        require(
            metrics["predictions_sha256"] == bundles["test"]["predictions_sha256"],
            id_ + ": report prediction hash",
        )
        rows = metrics["rows"]
        expected_keys = {
            (g, c, op)
            for g in ["overall"] + [f"snr_{s}" for s in range(-10, 11, 2)]
            for c in ["all"] + CLASSES
            for op in ("f1", "low_fa")
        }
        require(
            len(rows) == len(expected_keys)
            and {(r["group"], r["class"], r["operating_point"]) for r in rows} == expected_keys,
            id_ + ": missing or duplicate report rows",
        )
        for r in rows:
            tp, fp, fn = (r[k] for k in ("TP_obj", "FP_obj", "FN_obj"))
            require(
                tp + fn == r["N_obj"]
                and equal(r["Pd"], tp / (tp + fn))
                and equal(r["F1"], 2 * tp / (2 * tp + fp + fn)),
                id_ + ": metric arithmetic",
            )
            require(
                r["threshold"] == thresholds["operating_points"][r["operating_point"]]["threshold"],
                id_ + ": report threshold",
            )
            r["Precision"] = tp / (tp + fp)
        for group, c, op in expected_keys:
            if op == "f1":
                pair = [r for r in rows if r["group"] == group and r["class"] == c]
                require(
                    all(pair[0][k] == pair[1][k] for k in ("AP", "AP50", "AP75")),
                    id_ + ": AP affected by threshold",
                )
        # CSV and JSON from the original evaluation must agree, including counts and AP.
        with (ev / "report/metrics.csv").open(encoding="utf-8-sig") as f:
            original_csv = list(csv.DictReader(f))
        require(len(original_csv) == len(rows), id_ + ": CSV length")
        for c, r in zip(original_csv, rows):
            for key in ("group", "class", "operating_point"):
                require(c[key] == r[key], id_ + ": CSV keys")
            for key in ("AP", "AP50", "AP75", "Pd", "F1", "TP_obj", "FP_obj", "FN_obj"):
                require(equal(float(c[key]), r[key]), id_ + ": CSV value")
        if id_.startswith("yolo"):
            training = read(run / "lpi_training.json")
            require(
                training["status"] == "completed" and training["last_epoch"] == 199,
                id_ + ": incomplete training",
            )
            require(
                training["best_weights_sha256"] == bundles["test"]["identity"]["weights_sha256"],
                id_ + ": best weights hash",
            )
            with (run / "results.csv").open() as f:
                history = list(csv.DictReader(f))
            curve = [
                {
                    "epoch": int(x["epoch"]),
                    "AP": float(x["metrics/mAP50-95(B)"]),
                    "AP50": float(x["metrics/mAP50(B)"]),
                }
                for x in history
            ]
            require(len(curve) == 200 and curve[-1]["epoch"] == 200, id_ + ": epoch count")
            best = max(curve, key=lambda x: x["AP"])
            train_info = {
                "status": training["status"],
                "best": best,
                "final": curve[-1],
                "curve": curve,
                "seconds_csv": float(history[-1]["time"]),
                "actual_training": training["actual_training"],
                "peak_memory_mb": training["peak_memory_mb"],
                "best_epoch_basis": "maximum native validation mAP50-95 in results.csv",
            }
        else:
            training = read(run / "experiment_manifest.json")
            require(
                training["status"] == "completed"
                and read(run / "result_summary.json")["status"] == "completed",
                id_ + ": incomplete training",
            )
            lines = [json.loads(l) for l in (run / "metrics.json").open()]
            require(lines[-1]["iteration"] == steps, id_ + ": final iteration")
            curve = [
                {
                    "epoch": min((x["iteration"] + 1) * batch / 39600, 200),
                    "iteration": x["iteration"],
                    "AP": x["bbox/AP"] / 100,
                    "AP50": x["bbox/AP50"] / 100,
                }
                for x in lines
                if "bbox/AP" in x
            ]
            checkpoint = read(run / "best_checkpoint.json")
            best = max(curve, key=lambda x: x["AP"])
            require(
                best["iteration"] == checkpoint["best_iter"]
                and equal(best["AP"] * 100, checkpoint["best_metric"]),
                id_ + ": best iteration",
            )
            log = (run / "log.txt").read_text()
            require(f"{curve[-1]['AP']*100:.4f}" in log, id_ + ": final AP log confirmation")
            train_info = {
                "status": training["status"],
                "best": best,
                "final": curve[-1],
                "curve": curve,
                "execution": training["execution"],
                "parameters": training["parameters"],
                "timing_log": [
                    l
                    for l in log.splitlines()
                    if "Total training time:" in l or "Overall training speed:" in l
                ],
            }
        require(
            bundles["val"]["parameter_count_before_inference_fusion"]
            == bundles["test"]["parameter_count_before_inference_fusion"],
            id_ + ": parameter count",
        )
        model = {
            "id": id_,
            "label": label,
            "run": str(run.relative_to(ROOT)),
            "evaluation": str(ev.relative_to(ROOT)),
            "parameters": bundles["test"]["parameter_count_before_inference_fusion"],
            "batch": batch,
            "training": train_info,
            "bundles": bundles,
            "thresholds": thresholds["operating_points"],
            "background": metrics["background"],
            "minimum_snr": metrics["minimum_snr"],
            "rows": rows,
            "source_snapshot": snap,
            "audit": "passed",
            "evidence_sha256": {
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    ev / "evaluation.json",
                    ev / "thresholds.json",
                    ev / "report/metrics.json",
                    ev / "report/metrics.csv",
                    run / "config.yaml",
                ]
            },
        }
        summary["models"].append(model)
    summary["comparisons"] = []
    improved = [m for m in summary["models"] if m["id"] in ("lpi-001", "lpi-002")]
    baselines = [m for m in summary["models"] if m["id"] not in ("lpi-001", "lpi-002")]
    for a in improved:
        for b in baselines:
            ar, br = overall(a), overall(b)
            summary["comparisons"].append(
                {
                    "model": a["id"],
                    "baseline": b["id"],
                    "parameter_ratio": a["parameters"] / b["parameters"],
                    "parameter_reduction_fraction": 1 - a["parameters"] / b["parameters"],
                    **{
                        k + "_delta_pp": (ar[k] - br[k]) * 100
                        for k in ("AP", "AP50", "AP75", "Pd", "F1")
                    },
                    "FN_reduction": br["FN_obj"] - ar["FN_obj"],
                    "FN_reduction_fraction": 1 - ar["FN_obj"] / br["FN_obj"],
                    "FP_reduction": br["FP_obj"] - ar["FP_obj"],
                    "FP_reduction_fraction": 1 - ar["FP_obj"] / br["FP_obj"],
                }
            )
    a, b = improved
    summary["mnv4_vs_repvit"] = {
        "parameter_reduction_fraction": 1 - b["parameters"] / a["parameters"],
        "AP_delta_pp": (overall(b)["AP"] - overall(a)["AP"]) * 100,
        "Pd_delta_pp": (overall(b)["Pd"] - overall(a)["Pd"]) * 100,
    }
    (output / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return summary


def overall(model, op="f1"):
    return next(
        r
        for r in model["rows"]
        if r["group"] == "overall" and r["class"] == "all" and r["operating_point"] == op
    )


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def tables(data, output, document=None):
    models = data["models"]
    pct = lambda x: f"{100*x:.4f}"
    sections = {}
    sections["main"] = table(
        ["模型", "参数量", "AP / %", "AP50 / %", "AP75 / %", "Pd / %", "Precision / %", "F1 / %"],
        [
            [
                m["id"],
                f"{m['parameters']:,}",
                *[pct(overall(m)[k]) for k in ("AP", "AP50", "AP75", "Pd", "Precision", "F1")],
            ]
            for m in models
        ],
    )
    sections["operating"] = table(
        ["模型", "工作点", "阈值（显示值）", "TP", "FP", "FN", "Pd / %", "Precision / %", "F1 / %"],
        [
            [
                m["id"],
                op,
                f"{overall(m,op)['threshold']:.10g}",
                *[overall(m, op)[k] for k in ("TP_obj", "FP_obj", "FN_obj")],
                *[pct(overall(m, op)[k]) for k in ("Pd", "Precision", "F1")],
            ]
            for m in models
            for op in ("f1", "low_fa")
        ],
    )
    sections["background"] = table(
        ["模型", "工作点", "FP窗 / 总窗", "Pfa", "单侧95%上限"],
        [
            [
                m["id"],
                op,
                f"{m['background'][op]['FP_win']}/4950",
                f"{m['background'][op]['Pfa']:.9g}",
                f"{m['background'][op]['Pfa_upper95']:.9g}",
            ]
            for m in models
            for op in ("f1", "low_fa")
        ],
    )
    sections["deltas"] = table(
        ["改进模型 / 对照", "参数倍率", "ΔAP / 点", "ΔPd / 点", "FN减少 / %", "FP减少 / %"],
        [
            [
                c["model"] + " / " + c["baseline"],
                f"{c['parameter_ratio']:.4f}",
                f"{c['AP_delta_pp']:+.4f}",
                f"{c['Pd_delta_pp']:+.4f}",
                f"{c['FN_reduction']} / {c['FN_reduction_fraction']*100:.2f}",
                f"{c['FP_reduction']} / {c['FP_reduction_fraction']*100:.2f}",
            ]
            for c in data["comparisons"]
        ],
    )
    sections["training"] = table(
        ["模型", "预算 / Batch", "最佳验证 epoch", "最佳原生AP / %", "最终原生AP / %", "回落 / 点"],
        [
            [
                m["id"],
                f"200 / {m['batch']}",
                f"{m['training']['best']['epoch']:g}",
                pct(m["training"]["best"]["AP"]),
                pct(m["training"]["final"]["AP"]),
                f"{(m['training']['best']['AP']-m['training']['final']['AP'])*100:.4f}",
            ]
            for m in models
        ],
    )
    for op in ("f1", "low_fa"):
        sections["snr_" + op] = table(
            ["SNR / dB"] + [m["label"] + " AP / Pd (%)" for m in models],
            [
                [s]
                + [
                    f"{pct(r['AP'])} / {pct(r['Pd'])}"
                    for m in models
                    for r in m["rows"]
                    if r["snr_db"] == s and r["class"] == "all" and r["operating_point"] == op
                ]
                for s in range(-10, 11, 2)
            ],
        )
        sections["classes_" + op] = table(
            ["类别"] + [m["label"] + " AP / Pd (%)" for m in models],
            [
                [c]
                + [
                    f"{pct(r['AP'])} / {pct(r['Pd'])}"
                    for m in models
                    for r in m["rows"]
                    if r["group"] == "overall" and r["class"] == c and r["operating_point"] == op
                ]
                for c in CLASSES
            ],
        )
    for m in models:
        sections["snr_classes_" + m["id"]] = table(
            ["SNR / dB"] + [c + " AP / Pd_f1 / Pd_low (%)" for c in CLASSES],
            [
                [s]
                + [
                    " / ".join(
                        pct(x)
                        for x in (
                            next(
                                r
                                for r in m["rows"]
                                if r["snr_db"] == s
                                and r["class"] == c
                                and r["operating_point"] == "f1"
                            )["AP"],
                            *[
                                next(
                                    r
                                    for r in m["rows"]
                                    if r["snr_db"] == s
                                    and r["class"] == c
                                    and r["operating_point"] == op
                                )["Pd"]
                                for op in ("f1", "low_fa")
                            ],
                        )
                    )
                    for c in CLASSES
                ]
                for s in range(-10, 11, 2)
            ],
        )
    (output / "tables.md").write_text(
        "# 六模型完整数值表\n\n由 `comparison.json` 自动生成；AP/Pd/Precision/F1 为百分数，Pfa 为概率。\n\n"
        + "\n\n".join("## " + k + "\n\n" + v for k, v in sections.items())
        + "\n"
    )
    records = [{"model": m["id"], **r} for m in models for r in m["rows"]]
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Only generated blocks in the narrative are replaced, keeping prose human-editable.
    # 只有显式指定文档时替换生成区块；默认只写报告资源目录。
    doc = document
    if doc is not None:
        import re

        content = doc.read_text()
        for key, value in sections.items():
            pattern = r"<!-- table:" + re.escape(key) + r" -->.*?<!-- /table -->"
            content = re.sub(
                pattern,
                lambda _: "<!-- table:" + key + " -->\n" + value + "\n<!-- /table -->",
                content,
                flags=re.S,
            )
        doc.write_text(content)


def figures(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    models = data["models"]
    colors = [plt.get_cmap("tab10")(i) for i in range(len(models))]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    markers = [markers[i % len(markers)] for i in range(len(models))]

    def save(fig, name):
        fig.savefig(output / (name + ".png"), dpi=220, bbox_inches="tight")
        fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for m, c, mk in zip(models, colors, markers):
        x, y = m["parameters"] / 1e6, overall(m)["AP"] * 100
        ax.scatter(x, y, color=c, marker=mk, s=85, label=m["label"])
        # 参数对数轴上几个nano点非常接近，固定标注位置并连到真实点，避免互相遮挡。
        positions = {
            "R50": (80, 93.1),
            "RepViT": (16, 94.6),
            "MobileNetV4": (4.5, 94.6),
            "YOLO26n": (3.7, 90.8),
            "YOLO11n": (5.5, 89.5),
            "YOLOv8n": (4.2, 88.2),
        }
        ax.annotate(
            f'{m["label"]}\n{x:.2f} M, {y:.2f}%',
            (x, y),
            xytext=positions.get(m["label"], (x, y + 0.7)),
            ha="center",
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": c, "alpha": 0.65},
        )
    ax.set(
        xlabel="Parameters before inference fusion (millions)",
        ylabel="Test AP (%)",
        xscale="log",
        xlim=(1.8, 160),
        ylim=(87, 96),
    )
    ax.grid(alpha=0.2)
    save(fig, "parameters_ap")
    for name, metric, ops in [("ap_snr", "AP", ["f1"]), ("pd_snr", "Pd", ["f1", "low_fa"])]:
        fig, axes = plt.subplots(
            1,
            len(ops),
            figsize=(7 if len(ops) == 1 else 12, 4.5),
            squeeze=False,
            layout="constrained",
        )
        for ax, op in zip(axes[0], ops):
            for m, c, mk in zip(models, colors, markers):
                rows = [
                    r
                    for r in m["rows"]
                    if r["snr_db"] is not None
                    and r["class"] == "all"
                    and r["operating_point"] == op
                ]
                ax.plot(
                    [r["snr_db"] for r in rows],
                    [r[metric] * 100 for r in rows],
                    color=c,
                    marker=mk,
                    label=m["label"],
                )
            ax.set(
                xlabel="SNR (dB)",
                ylabel=f"Test {metric} (%)",
                title="AP: no operating threshold" if metric == "AP" else f"Validation-frozen {op}",
                xticks=list(range(-10, 11, 2)),
            )
            if metric == "Pd":
                ax.set_ylim(min(overall(m)["Pd"] for m in models) * 100 - 2, 100.1)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
        save(fig, name)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = np.arange(5)
    for i, (m, c) in enumerate(zip(models, colors)):
        vals = [
            next(
                r["AP"] * 100
                for r in m["rows"]
                if r["group"] == "overall" and r["class"] == cl and r["operating_point"] == "f1"
            )
            for cl in CLASSES
        ]
        width = 0.8 / len(models)
        ax.bar(
            x + (i - (len(models) - 1) / 2) * width,
            vals,
            width=width * 0.95,
            color=c,
            label=m["label"],
        )
    ax.set(xticks=x, xticklabels=CLASSES, ylabel="Test AP (%)", ylim=(0, 105))
    ax.legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.grid(axis="y", alpha=0.2)
    save(fig, "class_ap")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, op in zip(axes, ("f1", "low_fa")):
        for i, (m, c, mk) in enumerate(zip(models, colors, markers)):
            b = m["background"][op]
            p = b["Pfa"]
            u = b["Pfa_upper95"]
            ax.errorbar(
                i, p * 1e3, yerr=[[0], [(u - p) * 1e3]], fmt=mk, color=c, capsize=7, markersize=7
            )
            ax.annotate(
                f"{b['FP_win']}/4950",
                (i, u * 1e3),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set(
            xticks=range(len(models)),
            xticklabels=[m["label"] for m in models],
            ylabel="Pfa (x 10^-3)",
            title=f"{op}: point + one-sided 95% upper bound",
            ylim=(-0.07, 1.9),
            xlim=(-0.5, len(models) - 0.5),
        )
        ax.text(
            0.5,
            0.97,
            "Target Pfa < 10^-6 is not supported",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
        )
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", rotation=15)
    save(fig, "background_pfa")
    columns = 3
    nrows = math.ceil(len(models) / columns)
    fig, axes = plt.subplots(
        nrows, columns, figsize=(15, 3.5 * nrows), squeeze=False, layout="constrained"
    )
    for ax, m, c in zip(axes.flat, models, colors):
        curve = m["training"]["curve"]
        best = m["training"]["best"]
        ax.plot([r["epoch"] for r in curve], [r["AP"] * 100 for r in curve], color=c)
        ax.scatter([best["epoch"]], [best["AP"] * 100], color="black", marker="*", s=70, zorder=3)
        ax.set(
            title=m["label"] + f" (best epoch {best['epoch']:g})",
            xlabel="Epoch",
            ylabel="Native validation AP (%)",
            xlim=(0, 205),
        )
        ax.grid(alpha=0.2)
    for ax in axes.flat[len(models) :]:
        ax.set_visible(False)
    fig.suptitle("Training diagnostics: native metrics; not the unified test ranking", fontsize=12)
    save(fig, "training_validation")


def validate_summary(data):
    """防止旧四模型汇总误用于新的六模型图表，以及重复/缺失指标行。"""
    expected_ids = {spec[0] for spec in SPECS}
    ids = [model["id"] for model in data["models"]]
    require(
        len(ids) == len(expected_ids) and set(ids) == expected_ids,
        "需要六个固定模型，不接受缺失或重复模型",
    )
    expected_rows = {
        (group, category, point)
        for group in ["overall"] + [f"snr_{snr}" for snr in range(-10, 11, 2)]
        for category in ["all"] + CLASSES
        for point in ("f1", "low_fa")
    }
    for model in data["models"]:
        rows = model["rows"]
        require(
            len(rows) == 144
            and {(r["group"], r["class"], r["operating_point"]) for r in rows} == expected_rows,
            model["id"] + ": 指标行缺失或重复",
        )
        require(model["parameters"] > 0, model["id"] + ": 参数量无效")
        # 类别计数可直接加总；SNR计数中只有TP/FN/N_obj可与总体比较，
        # FP_obj总体还包含纯噪声图片的框，不能直接按SNR求和冒充总体FP。
        indexed = {(r["group"], r["class"], r["operating_point"]): r for r in rows}
        for group in {key[0] for key in expected_rows}:
            for point in ("f1", "low_fa"):
                total = indexed[group, "all", point]
                for count in ("TP_obj", "FP_obj", "FN_obj", "N_obj"):
                    require(
                        sum(indexed[group, category, point][count] for category in CLASSES)
                        == total[count],
                        model["id"] + ": 类别计数与总体不一致",
                    )
        for category in ["all"] + CLASSES:
            for point in ("f1", "low_fa"):
                for count in ("TP_obj", "FN_obj", "N_obj"):
                    require(
                        sum(
                            indexed[f"snr_{snr}", category, point][count]
                            for snr in range(-10, 11, 2)
                        )
                        == indexed["overall", category, point][count],
                        model["id"] + ": SNR计数与总体不一致",
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--document", type=Path, help="显式更新指定 Markdown 中的 table 生成区块")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    # 汇总工具只能写报告目录，不允许误把正式实验或冻结数据当作输出目录。
    protected = [ROOT / name for name in ("runs", "LPI_COCO", "SAR_COCO_ship", "panda_coco_data")]
    protected.append(ROOT / "docs/reports/lpi-four-models-20260928")
    require(
        not any(output == path or path in output.parents for path in protected),
        "输出目录不得位于运行或数据目录",
    )
    if args.document:
        document = args.document.resolve()
        require(
            document.is_file() and document.suffix == ".md" and ROOT / "docs" in document.parents,
            "正文必须是 docs 内已有的 Markdown",
        )
    else:
        document = None
    output.mkdir(parents=True, exist_ok=True)
    data = collect(output) if args.collect else read(output / "comparison.json")
    validate_summary(data)
    tables(data, output, document)
    figures(data, output)
    print("六模型报告已生成：", output)


if __name__ == "__main__":
    main()
