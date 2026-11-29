"""LPI experiment identity, immutable input checks and prediction interchange (no ML imports)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.validate_experiment_configs import resolved_config

DATA = ROOT / "LPI_COCO"
NAMES = ["LFM", "NLFM", "BPSK", "BFSK", "Frank"]
SEED = 40244023

def environment_python(env):
    """Resolve only the requested environment; importing static tools needs no Conda."""
    variable = {"Difdet": "DIFFUSIONDET_PYTHON", "yolo": "YOLO_PYTHON"}[env]
    override = os.environ.get(variable)
    if override:
        candidate = Path(override).expanduser().absolute()
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise ValueError(f"{variable} 不是可执行 Python：{candidate}")
        return candidate
    if Path(sys.prefix).name == env:
        return Path(sys.executable).absolute()
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        # A direct env/bin/python invocation does not always initialize Conda's shell hook.
        candidate = Path(sys.prefix).parent.parent / "bin/conda"
        if candidate.is_file():
            conda = str(candidate)
    if not conda:
        raise ValueError(f"找不到 Conda；请激活 {env} 或设置 {variable}")
    environments = json.loads(subprocess.check_output([conda, "env", "list", "--json"], text=True))
    matches = [Path(p) / "bin/python" for p in environments["envs"] if Path(p).name == env]
    if len(matches) != 1 or not matches[0].is_file():
        raise ValueError(f"无法唯一定位 Conda 环境 {env}；请设置 {variable}")
    return matches[0]


class EnvironmentPythons(Mapping):
    def __getitem__(self, key):
        return environment_python(key)

    def __iter__(self):
        return iter(("Difdet", "yolo"))

    def __len__(self):
        return 2


def discover_configs(root=ROOT):
    configs = {}
    for directory, yolo in (("configs/experiments/lpi", False), ("configs/yolo/lpi", True)):
        for path in sorted((Path(root) / directory).glob("*.yaml")):
            cfg = resolved_config(path)
            identity = cfg.get("name", "").split("__")[0] if yolo else cfg.get("EXPERIMENT", {}).get("ID", "")
            pattern = r"yolo-lpi-\d{3}" if yolo else r"lpi-\d{3}"
            if not re.fullmatch(pattern, identity):
                if path.name != "dataset.yaml":
                    raise ValueError(f"LPI 配置的实验 ID 无效：{path}")
                continue
            if identity in configs:
                raise ValueError(f"重复 LPI 实验 ID：{identity}")
            configs[identity] = path
    return configs


PYTHONS = EnvironmentPythons()
CONFIGS = discover_configs()
PROTOCOL = {
    "version": 1,
    "imgsz": 640,
    "batch": 1,
    "max_det": 100,
    "conf": 0.0,
    "seed": SEED,
    "matching_iou": 0.5,
    "score_comparison": ">=",
    "diffusion_seed": "sha256(seed:split:image_id) first 32 bits",
    "postprocess": {
        "diffusiondet": "native class-aware NMS 0.5; sample_step=1",
        "yolo11n/yolov8n": "class-aware NMS 0.7",
        "yolo26n": "native end2end",
    },
}


_SAMPLER_SETTINGS = {
    "transport": ("TRANSPORT", "diffusion"),
    "nfe": ("SAMPLE_STEP", 1),
    "proposals": ("NUM_PROPOSALS", 300),
    "ddim_eta": ("DDIM_ETA", 1.0),
    "box_renewal": ("BOX_RENEWAL", True),
    "renewal_threshold": ("RENEWAL_THRESHOLD", 0.5),
    "ensemble_mode": ("ENSEMBLE_MODE", "legacy_nonfinal"),
    "head_stage": ("INFERENCE_HEAD_STAGE", -1),
}
_TRANSPORT_SOLVERS = {"diffusion": "ddim", "flow_matching": "euler"}


def protocol_for_config(cfg):
    """Bind new DiffusionDet exports to the resolved sampler and postprocessing."""
    if "model" in cfg:
        return PROTOCOL

    settings = cfg.get("MODEL", {}).get("DiffusionDet", {})
    sampler = {
        name: settings.get(key, default) for name, (key, default) in _SAMPLER_SETTINGS.items()
    }
    transport = sampler["transport"]
    if transport not in _TRANSPORT_SOLVERS:
        raise ValueError(f"未知框传输方式：{transport!r}")
    sampler["solver"] = _TRANSPORT_SOLVERS[transport]
    if transport == "flow_matching":
        sampler["ddim_eta"] = None
    elif sampler["nfe"] is None:
        sampler["nfe"] = 1000  # DiffusionDet 的原生 full schedule
    return {
        **PROTOCOL,
        "version": 2,
        "sampler": sampler,
        "postprocess": {
            **PROTOCOL["postprocess"],
            "diffusiondet": {"class_aware_nms_iou": 0.5 if settings.get("USE_NMS", True) else None},
        },
    }


def validate_prediction_protocol(protocol):
    if protocol == PROTOCOL:
        return  # 固定主批次与 YOLO 保留原协议。
    try:
        sampler = protocol["sampler"]
        nms = protocol["postprocess"]["diffusiondet"]["class_aware_nms_iou"]
        settings = {key: sampler[name] for name, (key, _) in _SAMPLER_SETTINGS.items()}
        settings["USE_NMS"] = nms is not None
        if (
            type(sampler["nfe"]) is not int
            or sampler["nfe"] < 1
            or type(sampler["proposals"]) is not int
            or sampler["proposals"] < 1
            or type(sampler["head_stage"]) is not int
            or type(sampler["box_renewal"]) is not bool
            or sampler["ensemble_mode"] not in {"legacy_nonfinal", "all_steps", "final_only"}
            or not math.isfinite(sampler["renewal_threshold"])
            or (sampler["transport"] == "diffusion" and not math.isfinite(sampler["ddim_eta"]))
            or (
                sampler["transport"] == "flow_matching"
                and (sampler["box_renewal"] or sampler["ensemble_mode"] != "final_only")
            )
        ):
            raise ValueError("采样设置无效")
        expected = protocol_for_config({"MODEL": {"DiffusionDet": settings}})
        if protocol == expected:
            return
    except (KeyError, TypeError, ValueError):
        pass
    raise ValueError("预测协议无效或版本不受支持")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def git_state():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain")}


def run_python(env, script, *args):
    subprocess.run(
        [str(PYTHONS[env]), str(ROOT / script), *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
        check=True,
    )


def experiment(experiment_id):
    if experiment_id not in CONFIGS:
        raise ValueError(f"未知 LPI 实验：{experiment_id}; 可选 {list(CONFIGS)}")
    path = CONFIGS[experiment_id]
    cfg = resolved_config(path)
    yolo = experiment_id.startswith("yolo-")
    run = (
        ROOT / cfg["project"] / cfg["name"]
        if yolo
        else ROOT
        / cfg["EXPERIMENT"]["OUTPUT_ROOT"]
        / "lpi"
        / (experiment_id + "__" + cfg["EXPERIMENT"]["NAME"])
    )
    weights = run / ("weights/best.pt" if yolo else "model_best.pth")
    return path, cfg, run.resolve(), weights


def evaluation_run(experiment_id, run_dir):
    """Explicit relocated historical run, authenticated without modifying its files."""
    path, cfg, _, _ = experiment(experiment_id)
    run = Path(run_dir).resolve()
    if not run.name.startswith(experiment_id + "__"):
        raise ValueError("运行目录与实验 ID 不一致")
    frozen = run / "config.yaml"
    if not frozen.is_file():
        raise ValueError("运行目录缺少冻结 config.yaml")
    old = resolved_config(frozen)
    yolo = experiment_id.startswith("yolo-")
    identity = old.get("name", "").split("__")[0] if yolo else old.get("EXPERIMENT", {}).get("ID")
    if identity != experiment_id:
        raise ValueError("冻结配置与实验 ID 不一致")
    provenance = run / ("lpi_training.json" if yolo else "lpi_preflight.json")
    if not provenance.is_file() or read_json(provenance).get("config_sha256") != digest(cfg):
        raise ValueError("运行目录配置指纹不匹配")
    # Frozen native configs include defaults; compare the source-config leaves as well.
    from tools.validate_experiment_configs import flattened_leaves, normalized_value

    leaves = flattened_leaves(old)
    for key, value in flattened_leaves(cfg).items():
        if key not in leaves or normalized_value(leaves[key]) != normalized_value(value):
            raise ValueError(f"冻结配置不匹配：{key}")
    weights = run / ("weights/best.pt" if yolo else "model_best.pth")
    return path, cfg, run, weights


def runtime_yolo_data(path):
    """Materialize a repository-relative descriptor in cache, never in frozen data."""
    import yaml

    data = resolved_config(Path(path))
    data["path"] = str((ROOT / data.get("path", "LPI_COCO")).resolve())
    cache = ROOT / ".cache/lpi_data"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (digest(data) + ".yaml")
    if not target.exists():
        target.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    return target


def load_annotations(data_root, split):
    path = Path(data_root) / "annotations" / f"instances_{split}.json"
    coco = read_json(path)
    if coco["categories"] != [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]:
        raise ValueError("COCO 五类映射错误")
    images = {im["id"]: im for im in coco["images"]}
    if len(images) != len(coco["images"]):
        raise ValueError("重复 image_id")
    gt = {i: [] for i in images}
    annotation_ids = set()
    for ann in coco["annotations"]:
        if (
            ann["id"] in annotation_ids
            or ann["image_id"] not in gt
            or ann["category_id"] not in range(1, 6)
        ):
            raise ValueError("标注引用或 ID 错误")
        annotation_ids.add(ann["id"])
        if ann.get("iscrowd", 0):
            raise ValueError("本协议不支持 crowd")
        box = ann["bbox"]
        if len(box) != 4 or not all(math.isfinite(v) for v in box) or min(box[2:]) <= 0:
            raise ValueError("无效真实框")
        gt[ann["image_id"]].append(ann)
    for i, im in images.items():
        if "snr_db" not in im or "scene_id" not in im:
            raise ValueError("缺少 SNR/scene_id")
        if bool(gt[i]) != (im["snr_db"] is not None):
            raise ValueError("纯噪声必须没有 SNR，有信号图片必须有 SNR")
        if im["snr_db"] is not None and not math.isfinite(im["snr_db"]):
            raise ValueError("SNR 必须为有限数值")
        if (
            not (Path(data_root) / im["file_name"])
            .resolve()
            .is_relative_to(Path(data_root).resolve())
        ):
            raise ValueError("图片路径越界")
    return coco, images, gt


def check_dataset(data_root=DATA):
    """Check frozen summaries and every label against COCO, without modifying dataset."""
    data_root = Path(data_root)
    manifest = read_json(data_root / "dataset_manifest.json")
    if manifest["status"] != "completed" or manifest.get("preview"):
        raise ValueError("正式训练要求 completed 正式数据集")
    # Artifacts are the generator's immutable summaries, not caches generated by YOLO.
    for rel, expected in manifest["artifacts"].items():
        actual = sha256(data_root / rel)
        if actual != expected:
            raise ValueError(f"数据清单哈希不一致：{rel}")
    scenes = set()
    counts = {}
    for split, expected in [
        ("train", (39600, 95040, 3960)),
        ("val", (9900, 23760, 990)),
        ("test", (49500, 118800, 4950)),
    ]:
        coco, images, gt = load_annotations(data_root, split)
        counts[split] = (len(images), len(coco["annotations"]), sum(not x for x in gt.values()))
        if counts[split] != expected:
            raise ValueError(f"{split} 配额错误：{counts[split]}")
        split_scenes = {im["scene_id"] for im in images.values()}
        if split_scenes & scenes:
            raise ValueError("跨子集场景泄漏")
        scenes |= split_scenes
        for i, im in images.items():
            image_path = data_root / im["file_name"]
            if not image_path.is_file() or (im["height"], im["width"]) != (640, 640):
                raise ValueError(f"图片缺失或尺寸错误：{image_path}")
            label = data_root / "labels" / split / (image_path.stem + ".txt")
            rows = [
                list(map(float, line.split()))
                for line in label.read_text().splitlines()
                if line.strip()
            ]
            if len(rows) != len(gt[i]):
                raise ValueError(f"YOLO 框数不一致：{label}")
            expected_rows = []
            for a in gt[i]:
                x, y, w, h = a["bbox"]
                expected_rows.append(
                    [a["category_id"] - 1, (x + w / 2) / 640, (y + h / 2) / 640, w / 640, h / 640]
                )
            for row, ref in zip(sorted(rows), sorted(expected_rows)):
                if len(row) != 5 or any(
                    not math.isfinite(a) or abs(a - b) > 1e-8 for a, b in zip(row, ref)
                ):
                    raise ValueError(f"YOLO/COCO 不一致：{label}")
    return {"manifest_sha256": sha256(data_root / "dataset_manifest.json"), "counts": counts}


# 实现指纹覆盖源码全文和依赖版本，注释变化也会使 --reuse 拒绝旧预测。
# 论文汇总工具核验历史记录；预测复用的此严格逻辑不因此放宽；训练恢复单独检查配置/数据并保存源码快照。
def inference_implementation(config):
    yolo = "model" in resolved_config(Path(config))
    env_root = PYTHONS["yolo" if yolo else "Difdet"].parent.parent
    site = env_root / "lib/python3.10/site-packages"
    modules = (
        list((ROOT / "diffusiondet").rglob("*.py"))
        if not yolo
        else list((site / "ultralytics").rglob("*.py"))
    )
    if not yolo:
        modules += list((ROOT / "detectron2/modeling").rglob("*.py"))
        modules += list((ROOT / "detectron2/data").rglob("*.py"))
    modules += [
        ROOT / "tools" / name
        for name in ("lpi_common.py", "lpi_predict.py", "lpi_train.py", "lpi_yolo.py")
    ]
    packages = ["torch", "torchvision", "numpy", "ultralytics" if yolo else "timm"]
    versions = {name: sorted(p.name for p in site.glob(name + "-*.dist-info")) for name in packages}
    return digest(
        {"sources": {str(p): sha256(p) for p in sorted(set(modules))}, "packages": versions}
    )


def prediction_identity(config, weights, data_root, split):
    cfg = resolved_config(Path(config))
    return {
        "config_sha256": digest(cfg),
        "weights_sha256": sha256(weights),
        "annotations_sha256": sha256(Path(data_root) / "annotations" / f"instances_{split}.json"),
        "dataset_manifest_sha256": sha256(Path(data_root) / "dataset_manifest.json"),
        "split": split,
        "protocol": protocol_for_config(cfg),
        "implementation_sha256": inference_implementation(config),
    }


def load_predictions(bundle, data_root, split, expected_identity=None):
    bundle = Path(bundle)
    manifest = read_json(bundle / "manifest.json")
    if manifest.get("status") != "completed" or manifest["identity"]["split"] != split:
        raise ValueError("预测未完成或 split 错误")
    if expected_identity is not None and manifest["identity"] != expected_identity:
        raise ValueError("预测指纹与当前权重/配置/协议不一致，拒绝复用")
    _, images, _ = load_annotations(data_root, split)
    if manifest["identity"]["annotations_sha256"] != sha256(
        Path(data_root) / "annotations" / f"instances_{split}.json"
    ) or manifest["identity"]["dataset_manifest_sha256"] != sha256(
        Path(data_root) / "dataset_manifest.json"
    ):
        raise ValueError("预测与数据指纹不一致")
    if sha256(bundle / "predictions.jsonl") != manifest["predictions_sha256"]:
        raise ValueError("预测文件哈希不一致")
    predictions = {}
    with (bundle / "predictions.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            i = row["image_id"]
            if i not in images or i in predictions:
                raise ValueError("预测 image_id 未知或重复")
            values = row["detections"]
            if not isinstance(values, list) or len(values) > 100:
                raise ValueError("预测必须是最多 100 框的列表")
            for det in values:
                if (
                    det["category_id"] not in range(1, 6)
                    or not math.isfinite(det["score"])
                    or not 0 <= det["score"] <= 1
                ):
                    raise ValueError("预测类别或分数非法")
                box = det["bbox"]
                if len(box) != 4 or not all(math.isfinite(v) for v in box) or min(box[2:]) < 0:
                    raise ValueError("预测框非法")
            predictions[i] = values
    if set(predictions) != set(images) or manifest["image_count"] != len(images):
        raise ValueError("预测图片覆盖不完整（无预测图片也必须有记录）")
    return predictions, manifest
