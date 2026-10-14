#!/usr/bin/env python3
"""从冻结 LPI 训练集抽取带说明文件名的检查集，不重新生成或修改源数据。"""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("LFM", "NLFM", "BPSK", "BFSK", "Frank")
COLORS = ("#00bcd4", "#ff9800", "#76ff03", "#ff4081", "#c18bff")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def subtype(p):
    name = p["class_name"]
    if name in ("LFM", "NLFM"):
        name += "上扫" if p["direction"] > 0 else "下扫"
    if p["class_name"] == "NLFM":
        name += "曲率正" if p["curvature"] > 0 else "曲率负"
    if "code" in p:
        name += f'{len(p["code"])}码元'
    if "order" in p:
        name += f'{p["order"]}阶'
    return name


def support(scene):
    return max((p["intersection_over_smaller"] for p in scene["energy_support_overlap"]), default=0)


def select_scenes(scenes):
    """穷举类别组合和单类离散变体；连续参数仅选训练集经验极值。"""
    selected = {}

    def add(scene, group, reason):
        sid = scene["job"]["scene_id"]
        if sid not in selected:
            selected[sid] = {"scene": scene, "group": group, "reasons": []}
        selected[sid]["reasons"].append(reason)

    single = [s for s in scenes if len(s["parameters"]) == 1]
    groups = defaultdict(list)
    for s in single:
        groups[subtype(s["parameters"][0])].append(s)
    if len(groups) != 15:
        raise ValueError(f"单信号变体数量异常：{len(groups)}，预期 15")
    for key in sorted(groups, key=lambda x: (next(i for i, c in enumerate(CLASSES) if x.startswith(c)), x)):
        add(groups[key][0], "01_单信号变体", key)

    for count in range(2, 6):
        for combo in itertools.combinations(range(5), count):
            candidates = [s for s in scenes if tuple(s["job"]["classes"]) == combo]
            for forced in (False, True):
                pool = [s for s in candidates if s["job"]["force_overlap"] == forced]
                if not pool:
                    raise ValueError(f"缺少组合 {combo} force_overlap={forced}")
                # 自由放置取框重叠最少；条件重叠取实际能量支撑重叠最多。
                chosen = min(pool, key=lambda s: (-support(s) if forced else s["max_box_overlap"], s["job"]["scene_id"]))
                mode = "条件重叠" if forced else "自由放置"
                add(chosen, f'{"03" if forced else "02"}_{mode}组合', "+".join(CLASSES[i] for i in combo) + "_" + mode)

    components = [(s, p, box) for s in scenes for p, box in zip(s["parameters"], s["boxes"])]
    factors = {
        "载频": lambda p, b: p["fc_hz"],
        "脉宽": lambda p, b: p["length"],
        "到达时间": lambda p, b: p["start"],
        "扫频带宽": lambda p, b: p.get("bandwidth_hz"),
        "NLFM曲率绝对值": lambda p, b: abs(p["curvature"]) if "curvature" in p else None,
        "BFSK频率间隔": lambda p, b: p.get("spacing_hz"),
        "标注框高度": lambda p, b: b[3],
    }
    for name, value in factors.items():
        candidates = [(value(p, b), s, p) for s, p, b in components if value(p, b) is not None]
        for high in (False, True):
            _, scene, p = min(candidates, key=lambda x: (-x[0] if high else x[0], x[1]["job"]["scene_id"]))
            add(scene, "04_参数边界代表", f'{p["class_name"]}_{name}{"最大" if high else "最小"}')

    natural = [s for s in scenes if not s["job"]["force_overlap"] and support(s) >= 0.2]
    box_only = [s for s in scenes if s["max_box_overlap"] >= 0.2 and support(s) < 0.02]
    for pool, name in ((natural, "自由放置但自然能量重叠"), (box_only, "框重叠但能量支撑交集很小")):
        if not pool:
            raise ValueError(f"缺少重叠特例：{name}")
        add(pool[0], "05_重叠特例", name)
    for s in [s for s in scenes if not s["parameters"]][:3]:
        add(s, "06_纯噪声", "纯AWGN噪声_无目标_SNR不适用")
    return list(selected.values())


def make_figures(output, selected, categories):
    """标准科学绘图：图册中的框为独立绘图层，原始 PNG 不改动。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    from PIL import Image

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    def plot(ax, entry, boxes=True):
        with Image.open(output / entry["file_name"]) as im:
            pixels = np.asarray(im)[:, :, 0]
        # 仅图册缩略显示；vmin/vmax 固定，禁止逐图自动色阶。
        ax.imshow(pixels[::2, ::2], cmap="gray", vmin=0, vmax=255, extent=(0, 640, 640, 0), interpolation="nearest")
        if boxes:
            for ann in entry["annotations"]:
                x, y, w, h = ann["bbox"]
                color = COLORS[ann["category_id"] - 1]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1))
                ax.text(x, max(10, y - 5), categories[ann["category_id"]], color=color, fontsize=7,
                        bbox={"facecolor": "black", "alpha": 0.65, "pad": 0.5, "edgecolor": "none"})
        ax.set_title("纯噪声 · SNR不适用" if entry["snr_db"] is None else f'SNR {entry["snr_db"]:+d} dB', fontsize=9)
        ax.set_axis_off()

    # 五类各选一个单目标场景，展示全部 11 档，作为快速入口。
    examples = [next(s for s in selected if len(s["scene"]["parameters"]) == 1 and s["scene"]["parameters"][0]["class_name"] == c) for c in CLASSES]
    for boxes, name in ((False, "五类信号全SNR总览_原图.png"), (True, "五类信号全SNR总览_标注.png")):
        fig, axes = plt.subplots(5, 11, figsize=(24, 12))
        for row, s in enumerate(examples):
            for col, im in enumerate(s["images"]):
                plot(axes[row, col], im, boxes)
                if col == 0:
                    axes[row, col].text(-0.02, 1.14, subtype(s["scene"]["parameters"][0]), transform=axes[row, col].transAxes, fontsize=10)
        fig.suptitle("LPI训练集抽样 · 同行是同一场景的11档SNR · 时间向右、频率向上", fontsize=15)
        fig.subplots_adjust(left=0.015, right=0.99, top=0.92, bottom=0.01, wspace=0.05, hspace=0.3)
        fig.savefig(output / name, dpi=150)
        plt.close(fig)

    with PdfPages(output / "全部场景逐SNR标注图册.pdf") as pdf:
        for page, s in enumerate(selected, 1):
            fig, axes = plt.subplots(3, 4, figsize=(12, 10))
            for ax in axes.flat:
                ax.set_axis_off()
            for ax, im in zip(axes.flat, s["images"]):
                plot(ax, im)
            scene = s["scene"]
            title = " + ".join(subtype(p) for p in scene["parameters"]) or "纯AWGN噪声（无目标）"
            fig.suptitle(f'{page:02d} · {title}\n{scene["job"]["scene_id"]} · ' + "；".join(s["reasons"]), fontsize=11)
            axes.flat[-1].text(0, 0.9, f'源划分：train\n目标数：{len(scene["parameters"])}\n条件重叠：{scene["job"]["force_overlap"]}\n最大框重叠率：{scene["max_box_overlap"]:.4f}\n最大能量支撑重叠率：{support(scene):.4f}\n\n原图：640×640，无框无文字\n图册：缩略显示，框为真值\n时间向右，频率向上\n原始来源与参数见清单', transform=axes.flat[-1].transAxes, va="top", fontsize=10)
            fig.subplots_adjust(left=0.025, right=0.98, top=0.9, bottom=0.03, wspace=0.08, hspace=0.16)
            pdf.savefig(fig, dpi=100)
            plt.close(fig)
            s["pdf_page"] = page
            if page % 10 == 0:
                print(f"图册：{page}/{len(selected)} 页", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "LPI_COCO")
    parser.add_argument("--output", type=Path, default=ROOT / "LPI_预览小数据集")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        raise ValueError("预览必须写到源数据目录之外")
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有目录：{output}；请用 --output 指定新目录")
    manifest_hash = sha(source / "dataset_manifest.json")
    manifest = json.loads((source / "dataset_manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("源数据集尚未完成")

    def checked_json(relative):
        path = source / relative
        if sha(path) != manifest["artifacts"][relative]:
            raise ValueError(f"源文件哈希不符：{relative}")
        return json.loads(path.read_text())

    relative = "metadata/scenes.jsonl"
    if sha(source / relative) != manifest["artifacts"][relative]:
        raise ValueError("源场景元数据哈希不符")
    with (source / relative).open() as stream:
        scenes = [s for line in stream if (s := json.loads(line))["job"]["split"] == "train"]
    scenes.sort(key=lambda s: s["job"]["scene_id"])
    selected = select_scenes(scenes)
    if sha(source / "generation_config.yaml") != manifest["artifacts"]["generation_config.yaml"]:
        raise ValueError("冻结配置哈希不符")
    config = yaml.safe_load((source / "generation_config.yaml").read_text())
    if config["snr_db"] != list(range(-10, 11, 2)) or config["stft"]["image_size"] != 640:
        raise ValueError("本预览工具要求 lpi5-v1 的 11 档 SNR、640 输入")
    coco_source = checked_json("annotations/instances_train.json")
    coco_images = {im["id"]: im for im in coco_source["images"]}
    coco_anns = defaultdict(list)
    for ann in coco_source["annotations"]:
        coco_anns[ann["image_id"]].append(ann)
    coco = {"images": [], "annotations": [], "categories": coco_source["categories"]}
    output.mkdir(parents=True)
    records, files = [], {}
    for i, s in enumerate(selected, 1):
        sid = s["scene"]["job"]["scene_id"]
        shard = checked_json(f"metadata/shards/{sid}.json")
        s["images"] = []
        positive = bool(shard["parameters"])
        if [im["snr_db"] for im in shard["images"]] != (config["snr_db"] if positive else [None]):
            raise ValueError(f"SNR覆盖不完整：{sid}")
        description = "_".join(subtype(p) for p in shard["parameters"]) or "纯AWGN噪声_无目标"
        mode = "单信号" if len(shard["parameters"]) == 1 else ("条件重叠" if shard["job"]["force_overlap"] else "自由放置")
        if not positive:
            mode = "噪声窗"
        folder = Path("images") / s["group"] / f'{i:02d}_{sid}'
        (output / folder).mkdir(parents=True)
        label_folder = Path("labels") / s["group"] / f'{i:02d}_{sid}'
        (output / label_folder).mkdir(parents=True)
        for entry in shard["images"]:
            snr = "SNR不适用" if entry["snr_db"] is None else f'SNR{entry["snr_db"]:+03d}dB'
            name = f'{description}_{mode}_{snr}_{sid}.png'
            if len(name.encode()) > 255:
                raise ValueError(f"文件名过长：{name}")
            source_name = entry["file_name"]
            source_label = str(Path(source_name.replace("images/", "labels/", 1)).with_suffix(".txt"))
            image_path = folder / name
            label_path = label_folder / Path(name).with_suffix(".txt")
            for src, dst in ((source_name, image_path), (source_label, label_path)):
                data = (source / src).read_bytes()
                expected = shard["files"][src]
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"源文件哈希不符：{src}")
                (output / dst).write_bytes(data)  # 独立副本，用户修改预览不会改到正式数据。
                if sha(output / dst) != expected:
                    raise ValueError(f"复制后哈希不符：{dst}")
                files[str(dst)] = expected
            if coco_images[entry["id"]]["file_name"] != source_name or sorted(coco_anns[entry["id"]], key=lambda x: x["id"]) != sorted(entry["annotations"], key=lambda x: x["id"]):
                raise ValueError(f"COCO与分片不一致：{sid}")
            copied = dict(entry, file_name=str(image_path))
            s["images"].append(copied)
            coco["images"].append({k: v for k, v in copied.items() if k != "annotations"})
            coco["annotations"].extend(entry["annotations"])
            records.append({"图片": str(image_path), "信号说明": description, "SNR_dB": entry["snr_db"],
                            "场景": sid, "目标数": entry["target_count"], "放置方式": mode,
                            "选择原因": "；".join(s["reasons"]), "源图片": source_name, "SHA256": files[str(image_path)]})
    print(f"已复制 {len(records)} 张原图，{len(selected)} 个场景；开始生成图册", flush=True)
    (output / "annotations").mkdir()
    write_json(output / "annotations/instances_preview.json", coco)
    with (output / "图片来源与说明.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    make_figures(output, selected, {c["id"]: c["name"] for c in coco["categories"]})
    write_json(output / "场景参数与覆盖.json", selected)
    combinations = {tuple(s["scene"]["job"]["classes"]) for s in selected if s["scene"]["parameters"]}
    expected = {c for n in range(1, 6) for c in itertools.combinations(range(5), n)}
    if combinations != expected:
        raise ValueError("未覆盖全部31种非空类别组合")
    counts = {"images": len(records), "annotations": len(coco["annotations"]), "signal_scenes": sum(bool(s["scene"]["parameters"]) for s in selected),
              "noise_images": sum(r["目标数"] == 0 for r in records), "class_combinations": len(combinations), "single_signal_variants": 15,
              "multi_class_placement_cases": 52, "snr_db": config["snr_db"], "source_split": "train"}
    if sha(source / "dataset_manifest.json") != manifest_hash:
        raise ValueError("源清单在运行期间发生变化")
    write_json(output / "preview_manifest.json", {"status": "completed", "source": str(source), "source_manifest_sha256": manifest_hash,
               "extractor_sha256": sha(Path(__file__)), "selection_policy": "train-only; first scene per single subtype; min box overlap per free combination; max support overlap per forced combination; empirical parameter extrema; overlap counterexamples; first 3 noise scenes",
               "counts": counts, "files": files})
    lines = ["# LPI 预览小数据集", "", f'从正式 `LPI_COCO` 的 train 抽取 **{counts["images"]} 张原图、{counts["signal_scenes"]} 个含信号场景、{counts["noise_images"]} 个纯噪声窗**，共 {counts["annotations"]} 个标注框。', "",
             "## 先看这些文件", "", "- `五类信号全SNR总览_原图.png`：五类各一个固定场景，横向从 −10 到 +10 dB。",
             "- `五类信号全SNR总览_标注.png`：相同总览叠加 COCO 真值框。",
             "- `全部场景逐SNR标注图册.pdf`：每页一个场景，依次展示全部 11 档 SNR，并注明选择原因及重叠率。",
             "- `images/`：原始 640×640 RGB PNG 的独立副本，文件名写明信号变体、放置方式、SNR 和源场景。",
             "- `图片来源与说明.csv` / `场景参数与覆盖.json`：逐图来源、选择原因、逐分量精确参数、编码、框、噪声测量及 PDF 页码。",
             "- `annotations/instances_preview.json` / `labels/`：同源 COCO 子集及对应 YOLO TXT；纯噪声无框、TXT 为空。", "",
             "## 覆盖范围与读图方法", "", "覆盖全部 31 种非空类别组合；26 种多类组合各取自由放置和条件重叠两种代表。单信号覆盖 LFM 上/下扫、NLFM 上/下扫×曲率正/负、BPSK/BFSK 的 16/36/64 码元、Frank 4/6/8 阶，共 15 种变体，每个场景保留全部 11 档 SNR。另取七项参数的训练集经验最小/最大值、自然重叠和框/能量重叠不一致特例，以及三张纯 AWGN 噪声。重复入选场景合并并保留全部理由。", "",
             "载频、脉宽、到达时间、带宽、曲率幅度、频率间隔和随机编码无法穷举；这里覆盖类别组合与主要离散变化，不是所有参数笛卡尔积。边界样例是当前训练集观测到的极值，不一定达到配置端点；它们可能包含多个目标。", "",
             "图像时间向右增加，频率向上增加。同一场景跨 SNR 的信号参数和框相同，但每档噪声独立。纯噪声没有 SNR，不能标成 0 dB。自由放置也可能自然重叠；最大框重叠率与最大能量支撑重叠率均为交集/较小区域，两者不能混用。", "",
             "原图未调色、未裁剪、未叠字，SHA-256 与冻结分片一致；PDF/总览为固定灰度缩略绘图，真值框只在绘图层。细节检查请打开 images 下的原图。低 SNR 的目标即使肉眼不明显也保留真值框。", "",
             "本集仅供人工检查，抽样强调覆盖和极端情况，不保留总体分布，不用于报告模型测试指标。仅访问训练图片，未重新划分正式数据。", "",
             "## 场景目录与图册页码", "", "| PDF页 | 场景 | 信号说明 | 选择原因 |", "| ---: | --- | --- | --- |"]
    for s in selected:
        lines.append(f'| {s["pdf_page"]} | {s["scene"]["job"]["scene_id"]} | {" + ".join(subtype(p) for p in s["scene"]["parameters"]) or "纯噪声"} | {"；".join(s["reasons"])} |')
    lines += ["", "## 重建", "", "在仓库根目录使用 Difdet Python；默认拒绝覆盖已有目录：", "", "```bash", "PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python tools/prepare_lpi_preview.py --output LPI_预览小数据集_新副本", "```", ""]
    (output / "预览说明.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)
    print(f"预览完成：{output}", flush=True)


if __name__ == "__main__":
    main()
