"""Run the two full-data LPI transport tests from one frozen final checkpoint."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, suppress
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_manager import metadata_from_cfg, resolve_run_dir, validate_metadata
from tools.lpi_common import (
    DATA, NAMES, PYTHONS, ROOT, SEED, check_dataset, digest, experiment, git_state,
    load_annotations, load_predictions, prediction_identity, read_json, resolved_config,
    sha256, timestamp, write_json,
)

ARMS = ("ddim-test-001", "flow-test-001")
BASE, FLOW = ARMS
CONFIG_DIR = ROOT / "configs/experiments/test"
CACHE = ROOT / ".cache/lpi_transport_comparison"
PAIR = "ddim-test-001--flow-test-001"
MILESTONES = (3300, 6600)
BUDGET_SECONDS = 7 * 3600
SOURCE_SHA256 = "a2b3870cff3a171d32d0f42a984177c4423a23d03a840082df1b63cd616f0701"
SCHEDULE_BUFFERS = frozenset({
    "betas", "alphas_cumprod", "alphas_cumprod_prev", "sqrt_alphas_cumprod",
    "sqrt_one_minus_alphas_cumprod", "log_one_minus_alphas_cumprod",
    "sqrt_recip_alphas_cumprod", "sqrt_recipm1_alphas_cumprod", "posterior_variance",
    "posterior_log_variance_clipped", "posterior_mean_coef1", "posterior_mean_coef2",
})


def load_configs():
    """Check that transport and experiment metadata exhaust the pair differences."""
    configs, runs, comparable = {}, {}, []
    _, _, baseline_run, _ = experiment("lpi-002")
    source = baseline_run / "model_latest.pth"
    for identity, transport, pure_noise in zip(ARMS, ("diffusion", "flow_matching"), (0.0, 0.1)):
        path = CONFIG_DIR / f"{identity}.yaml"
        cfg = resolved_config(path)
        metadata = metadata_from_cfg(cfg)
        validate_metadata(metadata)
        if (metadata.experiment_id, metadata.dataset) != (identity, "lpi"):
            raise ValueError(f"测试配置身份不一致：{path}")
        options = cfg["MODEL"]["DiffusionDet"]
        solver = cfg["SOLVER"]
        actual = (
            options["TRANSPORT"], options["FLOW_T0_PROB"], options["NUM_PROPOSALS"],
            options["SAMPLE_STEP"], options["FLOW_ENDPOINT_LOSS_WEIGHT"],
            solver["IMS_PER_BATCH"], solver["MAX_ITER"], solver["CHECKPOINT_PERIOD"],
            solver["CHECKPOINT_RETENTION"], cfg["TEST"]["EVAL_PERIOD"],
        )
        if (actual != (transport, pure_noise, 500, 1, 0.0, 24, 6600, 3300, "all", 3300)
                or solver["EARLY_STOPPING"]["ENABLED"] or solver["AMP"]["ENABLED"]
                or cfg["MODEL"]["TIMM"]["PRETRAINED"]
                or (ROOT / cfg["MODEL"]["WEIGHTS"]).resolve() != source.resolve()
                or cfg["DATASETS"] != {"TRAIN": '("lpi_train",)', "TEST": '("lpi_val",)'}):
            raise ValueError(f"测试配置偏离配对协议：{path}")
        configs[identity] = path
        runs[identity] = resolve_run_dir(ROOT, metadata)
        del cfg["EXPERIMENT"], options["TRANSPORT"], options["FLOW_T0_PROB"]
        comparable.append(cfg)
    if comparable[0] != comparable[1]:
        raise ValueError("两臂的非传输配置不同")
    if read_json(baseline_run / "experiment_manifest.json")["status"] != "completed":
        raise ValueError("热启动来源 lpi-002 尚未完成")
    if ((baseline_run / "last_checkpoint").read_text().strip() != source.name
            or sha256(source) != SOURCE_SHA256):
        raise ValueError("lpi-002 最终权重校验失败")
    return configs, runs, source


def strict_state(model, state, *, remove_schedule=False):
    expected = model.state_dict()
    excluded = SCHEDULE_BUFFERS if remove_schedule else frozenset()
    if set(state) - set(expected) != excluded or set(expected) - set(state):
        raise ValueError("源权重键不一致，Flow 只允许排除旧 DDIM 调度缓冲区")
    if any(state[k].shape != v.shape or state[k].dtype != v.dtype for k, v in expected.items()):
        raise ValueError("源权重张量形状或 dtype 不一致")
    model.load_state_dict({key: state[key] for key in expected}, strict=True)


def source_state(path):
    import torch

    if sha256(path) != SOURCE_SHA256:
        raise ValueError("共享初始化权重已变化")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("iteration") != 329999:
        raise ValueError("热启动权重迭代号应为 329999")
    return checkpoint["model"]


def shared_fingerprint(model):
    from tools.lpi_diffusion_train import tensor_state_sha256

    return tensor_state_sha256(
        (k, v) for k, v in model.state_dict().items() if k not in SCHEDULE_BUFFERS
    )


def warm_start(cfg, model):
    source = ROOT / cfg.MODEL.WEIGHTS
    is_flow = cfg.MODEL.DiffusionDet.TRANSPORT == "flow_matching"
    strict_state(model, source_state(source), remove_schedule=is_flow)
    return {
        "shared_state_sha256": shared_fingerprint(model),
        "source_optimizer_reused": False,
        "removed_schedule_buffers": sorted(SCHEDULE_BUFFERS) if is_flow else [],
    }


def build_model(config, weights, *, device="cuda", initialize=False):
    import torch
    from detectron2.modeling import build_model as build
    from tools.lpi_predict import diffusion_config

    cfg = diffusion_config(config, weights)
    cfg.defrost()
    cfg.MODEL.DEVICE = device
    cfg.freeze()
    model = build(cfg)
    if initialize:
        warm_start(cfg, model)
    else:
        state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
        strict_state(model, state)
    return cfg, model.eval()


def check_start(configs, source):
    """Check all shared tensors and the actual one-step detector output on CPU."""
    import torch
    from detectron2.utils.env import seed_all_rng

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    fingerprints, outputs = [], []
    image = torch.arange(3 * 96 * 96, dtype=torch.float32).reshape(3, 96, 96) % 251
    for identity in ARMS:
        _, model = build_model(configs[identity], source, device="cpu", initialize=True)
        fingerprints.append(shared_fingerprint(model))
        with torch.inference_mode():
            seed_all_rng(SEED)
            result = model([{"image": image}])[0]["instances"]
        outputs.append((result.pred_boxes.tensor, result.scores, result.pred_classes))
    if fingerprints[0] != fingerprints[1] or not all(
        torch.equal(a, b) for a, b in zip(*outputs)
    ):
        raise ValueError("共享初始状态或 500 框单步输出不一致")
    return fingerprints[0]


def inspect_runs(configs, runs, identity, resume):
    """Accept only the same planned config or a verified run requested for resume."""
    index = {row["exp_id"]: row for row in read_json(ROOT / "summary.json")["experiments"]}
    states = {}
    for arm in ARMS:
        run, config = runs[arm], configs[arm]
        alternatives = [p for glob in (f"*/{arm}__*", f"yolo/*/{arm}__*")
                        for p in (ROOT / "runs").glob(glob)]
        if any(p.resolve() != run for p in alternatives):
            raise ValueError(f"发现非预期的同 ID 输出：{arm}")
        old = index.get(arm)
        if old and old.get("config") != str(config.relative_to(ROOT)):
            raise ValueError(f"索引中已有不同配置占用 {arm}")
        if not run.exists():
            if old and old["status"] != "planned":
                raise ValueError(f"已有历史记录占用 {arm}，本机缺少运行证据")
            states[arm] = "planned"
            continue
        if not resume:
            raise ValueError(f"已有运行目录：{run}。需要继续时显式指定 --resume")
        if read_json(run / "lpi_preflight.json")["comparison_identity"] != identity:
            raise ValueError(f"源权重、配置、数据或实现指纹发生变化：{run}")
        init = read_json(run / "lpi_initialization.json")
        if (init["initial_weights_sha256"] != SOURCE_SHA256
                or init["shared_state_sha256"] != identity["shared_state_sha256"]):
            raise ValueError(f"初始化证据不一致：{run}")
        status = read_json(run / "experiment_manifest.json")["status"]
        if status == "completed":
            require_complete(run)
        else:
            pointer = run / "last_checkpoint"
            marker = pointer.read_text().strip() if pointer.is_file() else ""
            if not marker or Path(marker).name != marker or not (run / marker).is_file():
                raise ValueError(f"无法恢复，未找到有效训练检查点：{run}")
        states[arm] = status
    return states


def require_complete(run):
    if not all(checkpoint_at(run, point).is_file() for point in MILESTONES):
        raise ValueError(f"完成的实验缺少同轮权重：{run}")
    result = read_json(run / "experiment_manifest.json")
    if result.get("status") != "completed":
        raise ValueError(f"训练未完成：{run}")


def checkpoint_at(run, step):
    return run / ("model_final.pth" if step == MILESTONES[-1] else f"model_{step - 1:07d}.pth")


def preflight(resume):
    from tools.lpi_common import inference_implementation
    from tools.lpi_train import check_environment

    configs, runs, source = load_configs()
    environment = check_environment()
    source_data = check_dataset()
    shared = check_start(configs, source)
    identity = {
        "configs": {arm: digest(resolved_config(path)) for arm, path in configs.items()},
        "data": source_data["manifest_sha256"],
        "source_weights_sha256": SOURCE_SHA256,
        "shared_state_sha256": shared,
        "implementation": inference_implementation(configs[BASE]),
        "trainer": {name: sha256(ROOT / name) for name in (
            "tools/compare_lpi_transports.py", "tools/lpi_diffusion_train.py", "train_net.py",
            "detectron2/engine/train_loop.py",
        )},
    }
    states = inspect_runs(configs, runs, identity, resume)
    work = CACHE / PAIR
    if resume:
        state = read_json(work / "state.json")
        if state.get("status") == "completed" or state.get("identity") != identity:
            raise ValueError("配对已完成或运行身份发生变化，不能恢复")
        if state["elapsed_seconds"] >= BUDGET_SECONDS:
            raise TimeoutError("配对已达到七小时预算上限")
    elif work.exists():
        raise ValueError(f"已有配对启动记录：{work}。需要继续时显式指定 --resume")
    print(f"预检通过：共享状态 {shared}，已核对单步输出及冻结数据。", flush=True)
    return configs, runs, source, environment, identity, states


def train_arm(config, preflight_path, resume):
    from tools.lpi_diffusion_train import main

    identity = read_json(preflight_path)["comparison_identity"]
    if identity["configs"].get(config.stem) != digest(resolved_config(config)):
        raise ValueError("训练配置在预检之后发生变化")
    args = [sys.argv[0], "--preflight", str(preflight_path), "--num-gpus", "1",
            "--config-file", str(config)]
    if resume:
        args.append("--resume")
    with patch.object(sys, "argv", args):
        main(initializer=warm_start)


@contextmanager
def gpu_lock():
    path = ROOT / ".cache/lpi_gpu.lock"
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock.fileno()


def gpu_worker(deadline, action, *args, lock_fd, reserve=0):
    remaining = deadline - time.monotonic() - reserve
    if remaining <= 0:
        raise TimeoutError("配对实验预算不足，保留已有产物")
    command = [sys.executable, "-B", str(Path(__file__).resolve()), action, *map(str, args)]
    with subprocess.Popen(command, cwd=ROOT, start_new_session=True, pass_fds=(lock_fd,)) as process:
        try:
            code = process.wait(timeout=remaining)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def seeds_for(images):
    return {
        image_id: int.from_bytes(hashlib.sha256(f"{SEED}:val:{image_id}".encode()).digest()[:4], "big")
        for image_id in images
    }


def frozen_val_groups(images, gt):
    from tools.screen_lpi_flow import select_scenes

    calibration, calibration_scenes = select_scenes(images, gt, (18, 9, 9, 9, 9), 66)
    probe, probe_scenes = select_scenes(images, gt, (18, 9, 9, 9, 9), 66, offset=1)
    assessment = sorted(set(images).difference(calibration))
    if (set(calibration_scenes) & {images[i]["scene_id"] for i in assessment}
            or set(probe_scenes) & set(calibration_scenes)):
        raise ValueError("阈值校准、验证留出或 loss 样本的场景分组错误")
    return {
        "annotation_sha256": sha256(DATA / "annotations/instances_val.json"),
        "calibration_ids": calibration,
        "assessment_ids": assessment,
        "probe_ids": probe,
        "diagnostic_ids": probe,
    }


def measure_common_loss(config, weights, group_file, output, initialize):
    """Use one fixed Gaussian query set and one set-loss for both transports."""
    import torch
    from detectron2.structures import BoxMode
    from diffusiondet.dataset_mapper import DiffusionDetDatasetMapper

    cfg, model = build_model(config, weights, initialize=initialize)
    _, images, gt = load_annotations(DATA, "val")
    ids = read_json(group_file)["probe_ids"]
    seeds = seeds_for(ids)
    mapper = DiffusionDetDatasetMapper(cfg, is_train=True)
    totals = defaultdict(float)
    # Keep all 660 images, including pure-noise windows. No training-mode BN updates.
    with torch.inference_mode():
        for offset in range(0, len(ids), 8):
            batch_ids = ids[offset:offset + 8]
            batch = [
                mapper({
                    **images[i], "file_name": str(DATA / images[i]["file_name"]),
                    "annotations": [{**ann, "bbox_mode": BoxMode.XYWH_ABS,
                                     "category_id": ann["category_id"] - 1} for ann in gt[i]],
                })
                for i in batch_ids
            ]
            batch_images, sizes = model.preprocess_image(batch)
            src = model.backbone(batch_images.tensor)
            features = [src[name] for name in model.in_features]
            states = torch.stack([
                torch.randn(model.num_proposals, 4, generator=torch.Generator().manual_seed(seeds[i]))
                for i in batch_ids
            ]).to(model.device)
            t = torch.full((len(batch),), model.num_timesteps - 1, device=model.device)
            logits, boxes = model._head_from_state(features, sizes, states, t)
            targets, _, _, _ = model.prepare_targets(
                [image["instances"].to(model.device) for image in batch]
            )
            predictions = {"pred_logits": logits[-1], "pred_boxes": boxes[-1]}
            if model.deep_supervision:
                predictions["aux_outputs"] = [
                    {"pred_logits": a, "pred_boxes": b} for a, b in zip(logits[:-1], boxes[:-1])
                ]
            losses = model.criterion(predictions, targets)
            for name, value in losses.items():
                totals[name] += len(batch) * float(value) * model.criterion.weight_dict.get(name, 1)
    components = {k: v / len(ids) for k, v in totals.items()}
    losses = {
        name: sum(v for k, v in components.items() if k == prefix or k.startswith(prefix + "_"))
        for name, prefix in (("classification", "loss_ce"), ("l1", "loss_bbox"), ("giou", "loss_giou"))
    }
    write_json(output, {
        "images": len(ids), "group_sha256": sha256(group_file), "weights_sha256": sha256(weights),
        "total_loss": sum(components.values()), **losses, "components": components,
    })


def full_val_report(bundle, groups, config, weights):
    from tools.lpi_metrics import build_statistics, coco_metrics, counts, false_alarm, select_thresholds, snr_groups

    coco, images, gt = load_annotations(DATA, "val")
    predictions, manifest = load_predictions(bundle, DATA, "val", prediction_identity(
        config, weights, DATA, "val"
    ))
    statistics = build_statistics(images, gt, predictions)
    calibration = {i: statistics[i] for i in groups["calibration_ids"]}
    points, _ = select_thresholds(calibration)
    assessment = set(groups["assessment_ids"])
    output = {}
    for name, snr, ids in snr_groups(images):
        measured = [i for i in ids if i in assessment]
        metrics = coco_metrics(coco, predictions, ids)
        for op, point in points.items():
            threshold = point["threshold"]
            rows = {}
            if threshold is not None:
                for category, class_name in enumerate(("all", *NAMES)):
                    row = counts(statistics, measured, threshold, category or None)
                    positive = row["TP_obj"] + row["FP_obj"]
                    rows[class_name] = {**row, "Precision": row["TP_obj"] / positive if positive else None}
            metrics[op] = rows
        output[name] = {"snr_db": snr, "scores": metrics}
    return {
        "identity": manifest["identity"], "predictions_sha256": manifest["predictions_sha256"],
        "latency_ms": manifest["model_latency_ms"], "calibration": points, "groups": output,
        "background": {
            op: false_alarm(statistics, assessment, point["threshold"]) if point["threshold"] is not None else None
            for op, point in points.items()
        },
    }


def native_history(run):
    raw = [json.loads(line) for line in (run / "metrics.json").read_text().splitlines()]
    losses = [
        {k: v for k, v in row.items() if k in {"iteration", "total_loss", "lr", "time", "data_time"}
         or k.startswith("loss_")}
        for row in raw if "total_loss" in row
    ]
    validation = {}
    for step in MILESTONES:
        candidates = [row for row in raw if "bbox/AP" in row and row["iteration"] in {step - 1, step}]
        if not candidates:
            raise ValueError(f"缺少 {step} 步对应的原生验证：{run}")
        validation[str(step)] = {k: candidates[-1][k] for k in ("iteration", "bbox/AP", "bbox/AP75")}
    terminal = [r["total_loss"] for r in losses if MILESTONES[-1] - 200 <= r["iteration"] <= MILESTONES[-1]]
    return {"validation": validation, "training_loss": losses, "terminal_loss_median": median(terminal)}


def small_val_data(directory, coco, images, groups):
    ids = set(groups["diagnostic_ids"])
    subset = {**coco, "images": [images[i] for i in sorted(ids)],
              "annotations": [ann for ann in coco["annotations"] if ann["image_id"] in ids]}
    split_dir = directory / "annotations"
    split_dir.mkdir(parents=True, exist_ok=False)
    write_json(split_dir / "instances_val.json", subset)
    write_json(directory / "dataset_manifest.json", {
        "status": "completed", "preview": True, "source_manifest_sha256": sha256(DATA / "dataset_manifest.json"),
        "annotations_sha256": sha256(split_dir / "instances_val.json"),
    })
    for image in subset["images"]:
        link = directory / image["file_name"]
        link.parent.mkdir(parents=True, exist_ok=True)
        os.link(DATA / image["file_name"], link)


def run_diagnostics(deadline, output, configs, runs, groups, coco, images, lock_fd):
    from tools.lpi_metrics import coco_metrics
    import yaml

    # Leave the completed full validation outputs intact if diagnostics cannot fit.
    if deadline - time.monotonic() < 12 * 60:
        return {"status": "skipped", "reason": "剩余时间优先保留单步全量 val"}
    area = output / "diagnostics"
    data_root = area / "data"
    small_val_data(data_root, coco, images, groups)
    ids = groups["diagnostic_ids"]
    results = {}
    for arm in ARMS:
        results[arm] = {}
        for nfe, boxes in ((1, 500), (2, 500), (3, 500), (1, 128)):
            arm_dir = area / arm / f"{boxes}boxes-{nfe}nfe"
            arm_dir.mkdir(parents=True)
            cfg = resolved_config(configs[arm])
            cfg["MODEL"]["DiffusionDet"].update(
                SAMPLE_STEP=nfe, NUM_PROPOSALS=boxes, DDIM_ETA=0.0
            )
            config = arm_dir / "config.yaml"
            config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            model = checkpoint_at(runs[arm], MILESTONES[-1])
            bundle = arm_dir / "val"
            gpu_worker(deadline, "_predict", config, model, data_root, bundle, lock_fd=lock_fd)
            predictions, manifest = load_predictions(bundle, data_root, "val")
            results[arm][arm_dir.name] = {
                "latency_ms": manifest["model_latency_ms"],
                "scores": coco_metrics(coco, predictions, ids)["all"],
                "bundle": str(bundle),
            }
    return {"status": "completed", "arms": results}


def pairs_report(path, result):
    """Write a compact human-readable summary alongside all component metrics."""
    rows = [
        "# LPI 末期权重框传输配对结果",
        "",
        "两组从同一来源的 LPI 最终参数与通用缓冲区起跑，重建 AdamW。",
        "同轮按原生全量 val 比较，末轮再按固定逐图 seed 导出预测。",
        "",
        "| 实验 | 3300 步原生 AP | 6600 步原生 AP | 6600 步固定种子 AP | 模型 P95 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        native = result["arms"][arm]["native"]["validation"]
        report = result["arms"][arm]["fixed_validation"]
        ap = report["groups"]["overall"]["scores"]["all"]["AP"] * 100
        latency = report["latency_ms"]["p95"]
        rows.append(
            f"| {arm} | {native['3300']['bbox/AP']:.4f}% | {native['6600']['bbox/AP']:.4f}% "
            f"| {ap:.4f}% | {latency:.2f} ms |"
        )
    reference = result["common_loss_reference"]["total_loss"]
    rows += [
        "", "## 共同输入 loss", "",
        f"起点参考 {reference:.6f}，接近判据上限 {reference * 1.1:.6f}。",
        "| 实验 | 3300 步 | 6600 步 | 判定 |",
        "| --- | ---: | ---: | --- |",
    ]
    for arm in ARMS:
        losses = result["arms"][arm]["common_loss"]
        gate = "通过" if result["arms"][arm]["near_terminal_loss"] else "超出上限"
        rows.append(
            f"| {arm} | {losses['3300']['total_loss']:.6f} | {losses['6600']['total_loss']:.6f} | {gate} |"
        )
    rows += [
        "", "该判据衡量两臂与同一份成熟检测器的共同高斯输入损失差距。正式独立训练的末期 loss 由全量实验测量。",
        "", "逐类和 SNR 指标、背景窗、分类/L1/GIoU 损失与原生训练轨迹见 [comparison.json](comparison.json)。",
        f"采样诊断状态为 `{result['diagnostics']['status']}`。累计用时 {result['elapsed_seconds'] / 3600:.2f} 小时。",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_pair(configs, runs, source, environment, identity, states, resume, lock_fd):
    from tools.lpi_source_snapshot import capture_source, persist_preflight
    from tools.summarize_experiments import safe_refresh

    work = CACHE / PAIR
    ledger = work / "state.json"
    if resume:
        state = read_json(ledger)
        if state.get("status") == "completed" or state.get("identity") != identity:
            raise ValueError("配对已完成或运行身份发生变化，不能恢复")
    else:
        work.mkdir(parents=True, exist_ok=False)
        state = {"identity": identity, "elapsed_seconds": 0.0}
    started = time.monotonic()
    previous = state["elapsed_seconds"]
    deadline = started + BUDGET_SECONDS - previous
    state["status"] = "running"
    write_json(ledger, state)
    try:
        for arm in ARMS:
            if states[arm] == "completed":
                continue
            attempt = work / f"{arm}-{timestamp()}"
            snapshot = capture_source(attempt / "source_snapshot")
            preflight_path = attempt / "preflight.json"
            write_json(preflight_path, {
                "comparison_identity": identity, "config_sha256": identity["configs"][arm],
                "source_weights": str(source), "source_weights_sha256": SOURCE_SHA256,
                "data": {"manifest_sha256": identity["data"]}, "environment": environment,
                "git": git_state(), "source_snapshot": snapshot,
            })
            continuing = states[arm] != "planned"
            try:
                gpu_worker(deadline, "_train", configs[arm], preflight_path, int(continuing),
                           lock_fd=lock_fd, reserve=30 * 60)
            finally:
                if continuing:
                    persist_preflight(preflight_path, runs[arm] / f"lpi_preflight-{timestamp()}.json")
            require_complete(runs[arm])
            init = read_json(runs[arm] / "lpi_initialization.json")
            if init["shared_state_sha256"] != identity["shared_state_sha256"]:
                raise ValueError(f"实际初始化偏离配对预检：{arm}")

        output = runs[FLOW] / "evaluations" / timestamp()
        output.mkdir(parents=True, exist_ok=False)
        state["evaluation"] = str(output)
        write_json(ledger, state)
        coco, images, gt = load_annotations(DATA, "val")
        groups = frozen_val_groups(images, gt)
        selection_path = output / "val_groups.json"
        write_json(selection_path, groups)
        reference_path = output / "loss-start.json"
        gpu_worker(deadline, "_probe", configs[BASE], source, selection_path, reference_path, 1,
                   lock_fd=lock_fd)
        result = {
            "arms": {}, "common_loss_reference": read_json(reference_path),
            "identity": identity,
            "comparability": {"full_val_AP": len(images), "operating_point_calibration": len(groups["calibration_ids"]),
                              "operating_point_evaluation": len(groups["assessment_ids"])},
        }
        reference = result["common_loss_reference"]["total_loss"]
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("共同输入参考 loss 无效")
        for arm in ARMS:
            arm_dir = output / arm
            arm_dir.mkdir()
            common = {}
            run = runs[arm]
            config = configs[arm]
            for step in MILESTONES:
                probe = arm_dir / f"loss-{step}.json"
                gpu_worker(deadline, "_probe", config, checkpoint_at(run, step), selection_path, probe, 0,
                           lock_fd=lock_fd)
                common[str(step)] = read_json(probe)
            weights = checkpoint_at(run, MILESTONES[-1])
            bundle = arm_dir / "val"
            gpu_worker(deadline, "_predict", config, weights, DATA, bundle, lock_fd=lock_fd)
            result["arms"][arm] = {
                "native": native_history(run), "common_loss": common,
                "near_terminal_loss": common[str(MILESTONES[-1])]["total_loss"] <= reference * 1.1,
                "fixed_validation": full_val_report(bundle, groups, config, weights),
                "run": str(run), "evaluation": str(bundle),
            }
        write_json(output / "primary_comparison.json", result)
        try:
            result["diagnostics"] = run_diagnostics(deadline, output, configs, runs, groups, coco, images, lock_fd)
        except (subprocess.TimeoutExpired, TimeoutError):
            result["diagnostics"] = {"status": "partial", "reason": "达到预算上限"}
        result["elapsed_seconds"] = previous + time.monotonic() - started
        write_json(output / "comparison.json", result)
        pairs_report(output / "report.md", result)
        state["status"] = "completed"
        print(f"配对报告：{output / 'report.md'}", flush=True)
    except BaseException:
        state["status"] = "interrupted"
        raise
    finally:
        state["elapsed_seconds"] = previous + time.monotonic() - started
        write_json(ledger, state)
        safe_refresh(ROOT)


def main():
    if len(sys.argv) > 1 and sys.argv[1].startswith("_"):
        action, *args = sys.argv[1:]
        if action == "_train":
            config, setup, resume = args
            train_arm(Path(config), Path(setup), resume == "1")
        elif action == "_probe":
            config, weights, groups, output, initialize = args
            measure_common_loss(Path(config), Path(weights), Path(groups), Path(output), initialize == "1")
        elif action == "_predict":
            from tools.lpi_predict import predict

            config, weights, data, output = map(Path, args)
            predict(config, weights, data, "val", output, timings=True)
        else:
            raise ValueError(f"未知内部阶段：{action}")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="核对环境、数据、配置、初始权重与单步输出")
    parser.add_argument("--resume", action="store_true", help="核验相同身份后恢复中断的配对测试")
    args = parser.parse_args()
    env = PYTHONS["Difdet"]
    if Path(sys.executable).absolute() != env and Path(sys.prefix).resolve() != env.parent.parent.resolve():
        os.execve(str(env), [str(env), str(Path(__file__).resolve()), *sys.argv[1:]],
                  {**os.environ, "PYTHONNOUSERSITE": "1"})
    with gpu_lock() as lock_fd:
        setup = preflight(args.resume)
        if not args.check_only:
            run_pair(*setup, resume=args.resume, lock_fd=lock_fd)


if __name__ == "__main__":
    main()
