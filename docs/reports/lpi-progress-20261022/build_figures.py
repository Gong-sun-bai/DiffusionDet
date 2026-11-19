#!/usr/bin/env python3
"""从冻结结果和已保存预测生成汇报图；不加载模型或调用推理。

首次在仓库内运行 --collect；此后默认仅使用本目录的 report_data.json 和
inputs/ 重绘。所有输出限制在本报告目录，原始实验与历史图表保持只读。
"""
import argparse
from contextlib import ExitStack
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIGURES = HERE / "figures"
CLASSES = ["LFM", "NLFM", "BPSK", "BFSK", "Frank"]
COLORS = ["#3879b5", "#d48027", "#2c945d", "#c75565", "#8a70ae", "#786354"]
CLASS_COLORS = ["#00ddff", "#ffb347", "#8cff55", "#ff70b8", "#d0a0ff"]
IDS = ["lpi-000", "lpi-001", "lpi-002", "yolo-lpi-001"]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def overlap(scene):
    return max((x["intersection_over_smaller"] for x in scene["energy_support_overlap"]), default=0)


def ground_truth(scene):
    return [{"category_id": p["class_id"], "bbox": b}
            for p, b in zip(scene["parameters"], scene["boxes"])]


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(right - left, 0) * max(bottom - top, 0)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0


def match(detections, targets, threshold):
    kept = sorted((d for d in detections if d["score"] >= threshold),
                  key=lambda d: d["score"], reverse=True)
    remaining = set(range(len(targets)))
    matches = []
    for pi, detection in enumerate(kept):
        candidates = [(iou(detection["bbox"], targets[gi]["bbox"]), gi)
                      for gi in sorted(remaining)
                      if detection["category_id"] == targets[gi]["category_id"]]
        if candidates:
            value, gi = max(candidates, key=lambda item: item[0])
            if value >= 0.5:
                remaining.remove(gi)
                matches.append({"prediction_index": pi, "target_index": gi, "iou": value})
    tp = len(matches)
    return {"TP": tp, "FP": len(kept) - tp, "FN": len(targets) - tp,
            "minimum_matched_iou": min((m["iou"] for m in matches), default=0),
            "matches": matches, "detections": kept}


def collect():
    import yaml

    source = ROOT / "docs/reports/lpi-six-models-20261013/comparison.json"
    summary = json.loads(source.read_text())
    assert summary["date"] == "2026-10-13" and len(summary["models"]) == 6
    audit = {"report_date": "2026-10-22", "result_date": summary["date"],
             "fixed_summary_sha256": sha(source), "small_files": [],
             "prediction_files": [], "resolved_runs": {}}
    run_paths = {}
    configurations = {}
    for model in summary["models"]:
        canonical = Path(model["run"])
        candidates = [ROOT / canonical, ROOT / (str(canonical) + "_orgin")]
        expected_config = model["evidence_sha256"][str(canonical / "config.yaml")]
        valid = [p for p in candidates if (p / "config.yaml").exists()
                 and sha(p / "config.yaml") == expected_config]
        if len(valid) != 1:
            raise RuntimeError(f"无法唯一定位冻结运行：{model['id']}")
        actual = valid[0]
        run_paths[model["id"]] = actual
        audit["resolved_runs"][model["id"]] = str(actual.relative_to(ROOT))
        for logical, expected in model["evidence_sha256"].items():
            file = actual / Path(logical).relative_to(canonical)
            digest = sha(file)
            assert digest == expected, f"固定证据哈希变化：{logical}"
            audit["small_files"].append({"logical_path": logical, "sha256": digest})
        configurations[model["id"]] = {"config": yaml.safe_load((actual / "config.yaml").read_text())}
        training = actual / "lpi_training.json"
        if training.exists():
            configurations[model["id"]]["actual_training"] = json.loads(training.read_text())["actual_training"]
    expected_manifest = summary["models"][0]["bundles"]["test"]["identity"]["dataset_manifest_sha256"]
    assert sha(ROOT / "LPI_COCO/dataset_manifest.json") == expected_manifest
    audit["dataset_manifest_sha256"] = expected_manifest
    dataset_manifest = json.loads((ROOT / "LPI_COCO/dataset_manifest.json").read_text())
    audit["dataset_artifacts"] = {}
    for relative in ["metadata/images.jsonl", "metadata/scenes.jsonl",
                     "annotations/instances_train.json", "annotations/instances_val.json",
                     "annotations/instances_test.json"]:
        actual_hash = sha(ROOT / "LPI_COCO" / relative)
        assert actual_hash == dataset_manifest["artifacts"][relative], relative
        audit["dataset_artifacts"][relative] = actual_hash
    images = {}
    with (ROOT / "LPI_COCO/metadata/images.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            images[row["id"]] = {k: row[k] for k in
                                  ["id", "file_name", "scene_id", "split", "snr_db", "target_count"]}
    scenes = {}
    with (ROOT / "LPI_COCO/metadata/scenes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            scenes[row["job"]["scene_id"]] = row

    image_index = {(im["scene_id"], im["snr_db"]): im for im in images.values()}
    single_scenes = {}
    multi_scenes = {}
    for scene_id, scene in sorted(scenes.items()):
        if scene["job"]["split"] != "train":
            continue
        n = len(scene["boxes"])
        if n == 1:
            single_scenes.setdefault(scene["parameters"][0]["class_name"], scene)
        if n in (3, 5) and overlap(scene) >= 0.2:
            multi_scenes.setdefault(n, scene)
    preview = []
    for name in CLASSES:
        scene = single_scenes[name]
        for snr in [-10, 0, 10]:
            preview.append({"image": image_index[(scene["job"]["scene_id"], snr)],
                            "targets": ground_truth(scene), "class": name})
    situations = [{"image": image_index[(multi_scenes[n]["job"]["scene_id"], -10)],
                   "targets": ground_truth(multi_scenes[n]), "energy_overlap": overlap(multi_scenes[n])}
                  for n in [3, 5]]
    noise = min((im for im in images.values() if im["split"] == "train" and im["target_count"] == 0),
                key=lambda row: row["id"])
    situations.append({"image": noise, "targets": []})

    models = {m["id"]: m for m in summary["models"]}
    chosen = {}
    paths = []
    for id_ in IDS:
        model = models[id_]
        stamp = Path(model["evaluation"]).name
        paths.append(run_paths[id_] / "evaluations" / stamp / "test/predictions.jsonl")
    digests = [hashlib.sha256() for _ in IDS]
    expected_ids = sorted(im["id"] for im in images.values() if im["split"] == "test")
    seen_count = 0
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in paths]
        for lines in zip_longest(*streams):
            assert all(line is not None for line in lines), "预测覆盖长度不一致"
            current = []
            for digest, line in zip(digests, lines):
                digest.update(line)
                current.append(int(re.search(rb'"image_id"\s*:\s*(\d+)', line[:100]).group(1)))
            assert len(set(current)) == 1 and current[0] == expected_ids[seen_count]
            seen_count += 1
            if len(chosen) == 2:
                continue
            image = images[current[0]]
            scene = scenes.get(image["scene_id"])
            kind = None
            if "success" not in chosen and image["snr_db"] == 0 and image["target_count"] == 1:
                kind = "success"
            if ("difficult" not in chosen and image["snr_db"] == -10
                    and image["target_count"] >= 2 and overlap(scene) >= 0.2):
                kind = "difficult"
            if kind is None:
                continue
            targets = ground_truth(scene)
            results = {id_: match(json.loads(line)["detections"], targets,
                                  models[id_]["thresholds"]["f1"]["threshold"])
                       for id_, line in zip(IDS, lines)}
            if kind == "success":
                qualifies = all(r["FP"] == r["FN"] == 0 and r["minimum_matched_iou"] >= 0.75
                                for r in results.values())
            else:
                qualifies = any(results[id_]["FP"] or results[id_]["FN"]
                                or results[id_]["minimum_matched_iou"] < 0.75
                                for id_ in ["lpi-001", "lpi-002"])
            if qualifies:
                chosen[kind] = {"image": image, "targets": targets, "results": results,
                                "energy_overlap": overlap(scene)}
                print("selected", kind, image["id"], image["scene_id"], flush=True)
    assert seen_count == 49500 and set(chosen) == {"success", "difficult"}
    for id_, path, digest in zip(IDS, paths, digests):
        value = digest.hexdigest()
        assert value == models[id_]["bundles"]["test"]["predictions_sha256"], id_ + " 预测哈希变化"
        audit["prediction_files"].append({"id": id_, "path": str(path.relative_to(ROOT)),
                                           "sha256": value, "image_count": seen_count})
        print("prediction hash passed", id_, flush=True)

    inputs = HERE / "inputs"
    inputs.mkdir(exist_ok=True)
    audit["input_images"] = []
    for row in preview + situations + list(chosen.values()):
        im = row["image"]
        src = ROOT / "LPI_COCO" / im["file_name"]
        shard_name = f"metadata/shards/{im['scene_id']}.json"
        shard_path = ROOT / "LPI_COCO" / shard_name
        assert sha(shard_path) == dataset_manifest["artifacts"][shard_name]
        shard = json.loads(shard_path.read_text())
        assert sha(src) == shard["files"][im["file_name"]]
        source_image = next(x for x in shard["images"] if x["id"] == im["id"])
        assert [{"category_id": x["category_id"], "bbox": x["bbox"]}
                for x in source_image["annotations"]] == row["targets"]
        destination = inputs / f"{im['split']}_{im['id']:09d}.png"
        shutil.copyfile(src, destination)
        im["local_file"] = str(destination.relative_to(HERE))
        im["sha256"] = sha(destination)
        audit["input_images"].append({"image_id": im["id"], "sha256": im["sha256"],
                                        "frozen_shard_sha256": dataset_manifest["artifacts"][shard_name]})
    data = {"summary": summary, "configurations": configurations,
            "preview": preview, "situations": situations, "examples": chosen,
            "selection_rules": {
                "preview": "每类训练集单目标最小scene_id；SNR=-10/0/+10；情景图为能量重叠>=0.2的首个3/5目标场景和首个纯噪声窗",
                "success": "测试0dB单目标，四模型f1工作点均无FP/FN且匹配IoU>=0.75的最小image_id",
                "difficult": "测试-10dB、多目标、实际能量重叠>=0.2，任一轻量模型f1工作点有FP/FN或匹配IoU<0.75的最小image_id"}}
    (HERE / "report_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    audit["scope"] = "固定小文件哈希、数据清单、四份完整test预测哈希和ID覆盖、所选样例独立匹配；未重算总体AP/匹配或重新推理。"
    audit["report_data_sha256"] = sha(HERE / "report_data.json")
    (HERE / "evidence.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return data


def style():
    # Matplotlib将该TTC的首个face注册为JP；直接使用其实际family避免中文退回DejaVu。
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        family = next((f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name), None)
        if family is None:
            raise RuntimeError("需要安装Noto CJK字体后绘图，不能用缺字字体生成报告。")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
                         "font.size": 11, "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#26374b", "text.color": "#26374b",
                         "axes.titleweight": "bold", "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / (name + ".png"), dpi=210, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def box(ax, x, y, w, h, text, color="#e7f0fa", fontsize=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.07",
                               facecolor=color, edgecolor="#8ca1b8", linewidth=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.55)


def arrow(ax, start, end, color="#697e94", dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                linewidth=1.5, color=color, linestyle="--" if dashed else "-"))


def row(model, group="overall", class_="all", op="f1"):
    return next(r for r in model["rows"] if r["group"] == group and r["class"] == class_
                and r["operating_point"] == op)


def draw_architecture():
    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    ax.set(xlim=(0, 14.2), ylim=(0, 6.4))
    ax.axis("off")
    ax.text(0.1, 6.13, "图像提供条件特征，扩散与细化发生在候选框上", fontsize=17, weight="bold")
    for x, text in [(0.15, "时频图\n3×640×640"), (2.6, "骨干网络\n四级特征"),
                    (5.05, "FPN p2～p5\n160 / 80 / 40 / 20")]:
        box(ax, x, 4.3, 2.05, 1.05, text)
    arrow(ax, (2.2, 4.82), (2.6, 4.82))
    arrow(ax, (4.65, 4.82), (5.05, 4.82))
    box(ax, 7.8, 3.25, 2.65, 2.1,
        "六级动态检测头\nRoIAlign → query交互\n动态变换 → 时间调制\n分类与框回归", "#e9f3eb")
    arrow(ax, (7.1, 4.82), (7.8, 4.82))
    box(ax, 11.2, 4.3, 2.45, 1.05, "推理输出\n五类标签 + 边界框", "#fff0df")
    arrow(ax, (10.45, 4.82), (11.2, 4.82))
    box(ax, 0.15, 2.55, 2.05, 1.0, "训练：真实框\n归一化、补齐500框", "#e9f3eb", 11)
    box(ax, 2.85, 2.55, 3.05, 1.0, "随机时间步 t∈[0,999]\n对框坐标加高斯噪声", "#e9f3eb", 11)
    arrow(ax, (2.2, 3.05), (2.85, 3.05))
    arrow(ax, (5.9, 3.05), (7.8, 3.9), "#2c945d")
    box(ax, 0.15, 0.9, 2.05, 1.0, "推理：随机框\n500个高斯候选", "#fff0df", 11)
    box(ax, 2.85, 0.9, 3.05, 1.0, "单步采样\n一次检测头调用 = 六级细化", "#fff0df", 11)
    arrow(ax, (2.2, 1.4), (2.85, 1.4))
    arrow(ax, (5.9, 1.4), (7.8, 3.45), "#d48027")
    box(ax, 7.8, 0.9, 2.65, 1.0, "时间步编码\n为各级特征提供 scale / shift", "#f0edf6", 10)
    arrow(ax, (9.12, 1.9), (9.12, 3.25))
    box(ax, 11.2, 1.65, 2.45, 1.75, "训练监督\nDynamic-K匹配\nFocal + L1 + GIoU\n各级辅助损失", "#e9f3eb", 11)
    arrow(ax, (10.45, 3.65), (11.2, 3.0), "#2c945d")
    ax.text(0.15, 0.15, "骨干/FPN对每张图提取一次；模型直接预测干净框 x0。图中空间尺寸对应640输入。", fontsize=11)
    save(fig, "01_network")


def draw_sharing():
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set(xlim=(0, 13.2), ylim=(0, 6.1))
    ax.axis("off")
    ax.text(0.15, 5.75, "保留六次细化，用共享权重压缩参数", fontsize=17, weight="bold")
    ax.text(0.15, 5.12, "原始模式：6套独立参数，各级可学习不同变换", fontsize=12)
    ax.text(0.15, 3.25, "完全共享：同一个完整动态头被连续调用6次", fontsize=12)
    for k in range(6):
        x = 0.4 + k * 2.08
        box(ax, x, 3.9, 1.62, 0.88, f"第{k+1}级\n参数 θ{k+1}", "#e7f0fa", 11)
        box(ax, x, 2.0, 1.62, 0.88, f"第{k+1}次调用\n同一参数 θ", "#e9f3eb", 11)
        if k < 5:
            arrow(ax, (x + 1.62, 4.34), (x + 2.08, 4.34))
            arrow(ax, (x + 1.62, 2.44), (x + 2.08, 2.44))
    box(ax, 1.8, 0.65, 9.6, 0.7, "实际只保存1套权重 θ；六级监督的梯度共同更新这一套参数", "#f0edf6", 12)
    for k in range(6):
        x = 1.21 + k * 2.08
        arrow(ax, (max(1.9, min(x, 11.3)), 1.35), (x, 2.0), "#8a70ae", True)
    ax.text(0.2, 0.1, "每次调用继续更新候选框和proposal特征。参数共享不等于删除stage，也不意味着计算量缩减六倍。", fontsize=11)
    save(fig, "02_weight_sharing")


def draw_synthesis():
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set(xlim=(0, 14.5), ylim=(0, 5.1))
    ax.axis("off")
    ax.text(0.1, 4.75, "时域合成含噪信号；标注来自干净分量", fontsize=17, weight="bold")
    items = ["五类复数波形\n随机调制参数", "按分量脉内SNR缩放\n时域叠加 + 复AWGN", "接收IQ整窗\nRMS归一化", "STFT → 线性功率\n固定时频网格", "固定dB灰度\n640×640 RGB"]
    for k, label in enumerate(items):
        x = 0.15 + 2.9 * k
        box(ax, x, 2.8, 2.5, 1.1, label, fontsize=11)
        if k < 4:
            arrow(ax, (x + 2.5, 3.35), (x + 2.9, 3.35))
    box(ax, 0.15, 0.75, 4.3, 1.1, "每个干净分量单独计算功率图\n时间/频率边缘能量0.5%～99.5%区间", "#e9f3eb", 11)
    arrow(ax, (1.4, 2.8), (1.4, 1.85), "#2c945d")
    box(ax, 5.2, 0.75, 3.5, 1.1, "真实能量框\n同场景11档SNR共用", "#e9f3eb", 11)
    arrow(ax, (4.45, 1.3), (5.2, 1.3), "#2c945d")
    box(ax, 10.5, 0.75, 3.4, 1.1, "同源图像与标签\nCOCO / YOLO", "#fff0df", 11)
    arrow(ax, (8.7, 1.3), (10.5, 1.3))
    arrow(ax, (13, 2.8), (13, 1.85))
    ax.text(0.15, 0.1, "先按场景划分，再展开SNR版本；纯噪声独立生成、无框、无SNR。禁止逐图自动调色。", fontsize=11)
    save(fig, "03_synthesis")


def image_panel(ax, case, detections=None, labels=True, crop=None):
    im = np.asarray(Image.open(HERE / case["image"]["local_file"]))[:, :, 0]
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#c2cbd4")
    label_positions = []
    for target in case["targets"] if detections is None else detections:
        x, y, w, h = target["bbox"]
        color = CLASS_COLORS[target["category_id"] - 1]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.3))
        if labels:
            text = CLASSES[target["category_id"] - 1]
            if "score" in target:
                text += f" {target['score']:.2f}"
            label_y = y - 4
            label_width = len(text) * 7
            while any(x < old_x + old_width and x + label_width > old_x
                      and abs(label_y - old_y) < 19
                      for old_x, old_y, old_width in label_positions):
                label_y -= 20
            label_positions.append((x, label_y, label_width))
            ax.text(x, label_y, text, fontsize=7, color=color, va="bottom",
                    bbox={"facecolor": "#17202b", "alpha": 0.82, "edgecolor": "none", "pad": 0.6})
    if crop is not None:
        x0, y0, x1, y1 = crop
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)


def draw_preview(data):
    fig, axes = plt.subplots(5, 3, figsize=(10, 13))
    for i, case in enumerate(data["preview"]):
        ax = axes.flat[i]
        image_panel(ax, case, labels=False)
        snr = case["image"]["snr_db"]
        ax.set_title(f"{case['class']} · {snr:+d} dB", fontsize=12, pad=6)
        x, y, w, h = case["targets"][0]["bbox"]
        position = [0.05, 0.06 if y + h / 2 < 320 else 0.72, 0.9, 0.21]
        inset = ax.inset_axes(position)
        im = np.asarray(Image.open(HERE / case["image"]["local_file"]))[:, :, 0]
        inset.imshow(im, cmap="gray", vmin=0, vmax=255)
        inset.set(xlim=(max(0, x-15), min(640, x+w+15)),
                  ylim=(min(640, y+h+10), max(0, y-10)), xticks=[], yticks=[])
        inset.set_aspect("auto")
        inset.text(0.01, 0.98, "局部 · 同灰度", transform=inset.transAxes, fontsize=6,
                   va="top", color="white", bbox={"facecolor": "black", "alpha": 0.6, "pad": 0.8})
    fig.suptitle("五类训练样本：同场景改变SNR，真实框保持一致", fontsize=17, weight="bold", y=0.997)
    fig.tight_layout(h_pad=1.1, w_pad=1)
    save(fig, "04_five_classes")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
    for ax, case in zip(axes, data["situations"]):
        image_panel(ax, case)
        count = len(case["targets"])
        title = f"{count}分量 · −10 dB" if count else "纯噪声 · SNR不适用"
        ax.set_title(title, fontsize=13)
    fig.suptitle("多分量重叠与独立背景窗（训练集）", fontsize=16, weight="bold", y=1.03)
    fig.tight_layout()
    save(fig, "05_overlap_noise")


def draw_results(data):
    models = data["summary"]["models"]
    labels = [m["label"] for m in models]
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    offsets = [(0, -35), (30, 25), (-48, 35), (13, 33), (48, 0), (23, -35)]
    for model, color, offset in zip(models, COLORS, offsets):
        x, y = model["parameters"] / 1e6, row(model)["AP"] * 100
        ax.scatter(x, y, s=115, color=color, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(f"{model['label']}\n{x:.2f}M / {y:.2f}%", (x, y), xytext=offset,
                    textcoords="offset points", ha="center", fontsize=11,
                    arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.8})
    ax.set(xscale="log", xlim=(1.7, 180), ylim=(87.8, 94.7), xlabel="融合前参数量 / 百万个（对数轴）", ylabel="统一 test AP / %")
    ax.set_title("整体方案的精度与模型体量", fontsize=16, pad=14)
    ax.grid(alpha=0.16)
    save(fig, "06_parameters_ap")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    snrs = list(range(-10, 11, 2))
    for model, color in zip(models, COLORS):
        for ax, metric in zip(axes, ["AP", "Pd"]):
            values = [row(model, f"snr_{snr}")[metric] * 100 for snr in snrs]
            ax.plot(snrs, values, marker="o", ms=3.5, lw=1.7, color=color, label=model["label"])
            ax.set(xticks=snrs, xlabel="分量脉内 SNR / dB", ylabel=metric + " / %")
            ax.grid(alpha=0.16)
    axes[0].set_title("AP：不套固定工作阈值")
    axes[1].set_title("Pd：验证集冻结的F1工作点")
    axes[0].set_ylim(86.5, 95.3)
    axes[1].set_ylim(90.5, 100)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "07_snr")

    values = np.array([[row(model, class_=name)["AP"] * 100 for name in CLASSES] for model in models])
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    heatmap = ax.imshow(values, cmap="YlGnBu", vmin=75, vmax=100, aspect="auto")
    ax.set(xticks=range(5), xticklabels=CLASSES, yticks=range(6), yticklabels=labels)
    for i in range(6):
        for j in range(5):
            ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if values[i,j] > 91 else "#17324b")
    ax.set_title("各类别统一 test AP / %", fontsize=16, pad=14)
    fig.colorbar(heatmap, ax=ax, fraction=0.035, pad=0.03, label="AP / %")
    fig.tight_layout()
    save(fig, "08_class_ap")

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.5), sharex=True)
    for ax, model, color in zip(axes.flat, models, COLORS):
        training = model["training"]
        curve = training["curve"]
        ax.plot([r["epoch"] for r in curve], [r["AP"] * 100 for r in curve], color=color, lw=1.4)
        best = training["best"]
        ax.scatter(best["epoch"], best["AP"]*100, marker="*", s=120, color=color, edgecolors="black", linewidths=0.4, zorder=3)
        ax.set_title(f"{model['label']} · best epoch {best['epoch']:g}", fontsize=12)
        ax.set(xlim=(0, 205), xlabel="epoch", ylabel="原生 val AP / %")
        ax.grid(alpha=0.15)
        ax.text(0.97, 0.05, f"best {best['AP']*100:.2f}%\nfinal {training['final']['AP']*100:.2f}%",
                ha="right", transform=ax.transAxes, fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    fig.suptitle("训练诊断：各框架原生验证曲线（分面纵轴独立）", fontsize=16, weight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "09_training")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for model, color in zip(models, COLORS):
        first, second = row(model), row(model, op="low_fa")
        axes[0].plot([first["FP_obj"], second["FP_obj"]], [first["Pd"]*100, second["Pd"]*100], color=color, alpha=0.65)
        axes[0].scatter(first["FP_obj"], first["Pd"]*100, color=color, s=48, label=model["label"])
        axes[0].scatter(second["FP_obj"], second["Pd"]*100, color=color, marker="^", s=60)
    axes[0].set(xscale="log", xlabel="全部测试图的错误框 FP_obj（对数轴）", ylabel="Pd / %", ylim=(92, 100.2))
    axes[0].set_title("圆点：F1；三角：low_fa（仅连接两工作点）", fontsize=11)
    axes[0].grid(alpha=0.16)
    axes[0].legend(fontsize=9, loc="lower right", frameon=False, ncol=2)
    ax = axes[1]
    for offset, op, marker in [(-0.12, "f1", "o"), (0.12, "low_fa", "^")]:
        for i, (model, color) in enumerate(zip(models, COLORS)):
            bg = model["background"][op]
            x = i + offset
            ax.plot([x, x], [bg["Pfa"]*1e4, bg["Pfa_upper95"]*1e4], color=color, lw=1.3)
            ax.plot(x, bg["Pfa_upper95"]*1e4, marker="_", color=color, ms=8)
            ax.scatter(x, bg["Pfa"]*1e4, color=color, marker=marker, s=40, zorder=3)
    ax.set(xticks=range(6), xticklabels=labels, ylim=(-0.9, 17.5), ylabel="背景窗 Pfa（单位：1e-4）")
    ax.tick_params(axis="x", labelrotation=35, labelsize=9)
    ax.set_title("点：实测比例；上端帽：单侧95%上限", fontsize=11)
    ax.axhline(0, color="#b9c4cf", lw=0.7)
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout(w_pad=2)
    save(fig, "10_operating_points")


def draw_examples(data):
    names = {m["id"]: m["label"] for m in data["summary"]["models"]}
    fig, axes = plt.subplots(2, 5, figsize=(15, 4.6))
    for r, kind in enumerate(["success", "difficult"]):
        case = data["examples"][kind]
        boxes = [target["bbox"] for target in case["targets"]]
        x0 = max(0, min(b[0] for b in boxes) - 35)
        x1 = min(640, max(b[0] + b[2] for b in boxes) + 35)
        y0 = max(0, min(b[1] for b in boxes) - 55)
        y1 = min(640, max(b[1] + b[3] for b in boxes) + 55)
        crop = [x0, y0, x1, y1]
        case["display_crop_xyxy"] = crop
        for col, id_ in enumerate([None] + IDS):
            ax = axes[r, col]
            result = case["results"].get(id_) if id_ else None
            image_panel(ax, case, None if id_ is None else result["detections"], crop=crop)
            ax.set_aspect("equal")
            if id_ is None:
                title = f"真值 · {len(case['targets'])}目标"
            else:
                title = f"{names[id_]}\nTP {result['TP']} / FP {result['FP']} / FN {result['FN']}"
            ax.set_title(title, fontsize=11, pad=8)
            if id_ is not None:
                ax.text(0.02, 0.025, f"最小匹配IoU {result['minimum_matched_iou']:.3f}",
                        transform=ax.transAxes, color="white", fontsize=9,
                        bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 2})
        label = "正常例 · 0 dB" if kind == "success" else "重叠难例 · −10 dB"
        axes[r, 0].set_ylabel(f"{label}\nimage_id={case['image']['id']}", fontsize=11)
    fig.suptitle("实际预测对比：每行采用同一裁剪、固定灰度与各模型冻结的F1阈值", fontsize=16, weight="bold", y=1.015)
    fig.tight_layout(h_pad=2.3, w_pad=1.1)
    save(fig, "11_predictions")
    # 裁剪坐标仅描述展示；不改变输入PNG或预测框。
    (HERE / "examples.json").write_text(json.dumps({"selection_rules": data["selection_rules"],
                                                    "examples": data["examples"]}, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="只读收集固定证据并保存本目录绘图输入")
    args = parser.parse_args()
    data = collect() if args.collect else json.loads((HERE / "report_data.json").read_text())
    style()
    draw_architecture()
    draw_sharing()
    draw_synthesis()
    draw_preview(data)
    draw_results(data)
    draw_examples(data)
    print("报告配图已生成：", FIGURES)


if __name__ == "__main__":
    main()
