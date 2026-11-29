"""Train and compare protected LPI box-transport pilots without reading the formal test split."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import suppress
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml

from tools.lpi_common import (
    DATA, PYTHONS, ROOT, experiment, load_annotations, read_json, sha256, timestamp, write_json,
)
from tools.smoke_lpi import assert_test_id_available


PILOT_ROOT = ROOT / ".cache/lpi_flow_pilot"
RUN_ROOT = ROOT / "runs/lpi"
SOURCE_EXPERIMENT = "lpi-002"
TEST_IDS = {
    "diffusion": "lpi-test-013",
    "flow": "lpi-test-014",
    "time-zero": "lpi-test-015",
    "paired-endpoint": "lpi-test-016",
}
CANDIDATES = ("flow", "time-zero", "paired-endpoint")
SNRS = tuple(range(-10, 11, 2))
MILESTONES = (440, 1320)
GPU_SECONDS = 4 * 60 * 60


def cache_file(name):
    return PILOT_ROOT / (name + ".json")


def run_name(variant):
    return "mnv4-flow-pilot-" + variant


def scene_order(scene_id):
    return hashlib.sha256(f"lpi-flow-v1:{scene_id}".encode()).digest(), scene_id


def select_scenes(images, gt, quotas, noise_quota, offset=0):
    """Select one block per target-count stratum plus an independent noise block."""
    scenes = defaultdict(list)
    for image_id, image in images.items():
        scenes[image["scene_id"]].append(image_id)
    strata = defaultdict(list)
    for scene, ids in scenes.items():
        target_counts = {len(gt[i]) for i in ids}
        snrs = [images[i]["snr_db"] for i in ids]
        if target_counts == {0} and snrs == [None]:
            strata[0].append(scene)
        elif len(target_counts) == 1 and 1 <= next(iter(target_counts)) <= 5 and (
            len(ids) == len(SNRS) and None not in snrs and tuple(sorted(snrs)) == SNRS
        ):
            strata[next(iter(target_counts))].append(scene)
        else:
            raise ValueError(f"LPI 场景不完整或标注数量不一致：{scene}")
    selected = []
    for count, quota in enumerate((noise_quota, *quotas)):
        block = sorted(strata[count], key=scene_order)[offset * quota : (offset + 1) * quota]
        if len(block) != quota:
            raise ValueError(f"LPI 抽样目标数 {count} 的可用场景不足 {quota}")
        selected.extend(block)
    return sorted(i for scene in selected for i in scenes[scene]), sorted(selected)


def frozen_data():
    output = PILOT_ROOT / "scene-data-v1"
    source = {
        "manifest": sha256(DATA / "dataset_manifest.json"),
        "annotations": {
            split: sha256(DATA / "annotations" / f"instances_{split}.json")
            for split in ("train", "val")
        },
    }
    groups = ("train", "val", "val_confirm")
    if output.exists():
        manifest = read_json(output / "dataset_manifest.json")
        if (
            manifest.get("status") != "completed"
            or manifest.get("source") != source
            or set(manifest.get("groups", {})) != set(groups)
            or any(
                sha256(output / "annotations" / f"instances_{group}.json")
                != manifest["groups"][group]["annotations_sha256"]
                for group in groups
            )
        ):
            raise ValueError(f"冻结子集校验失败：{output}")
        return output

    train = load_annotations(DATA, "train")
    validation = load_annotations(DATA, "val")
    specifications = {
        "train": (train, "train", (72, 36, 36, 36, 36), 264, 0),
        "val": (validation, "val", (18, 9, 9, 9, 9), 66, 0),
        "val_confirm": (validation, "val", (18, 9, 9, 9, 9), 66, 1),
    }
    manifest = {"status": "completed", "preview": True, "source": source, "groups": {}}
    with tempfile.TemporaryDirectory(dir=PILOT_ROOT) as temporary:
        staged = Path(temporary) / "data"
        (staged / "annotations").mkdir(parents=True)
        for group, (original, split, quotas, noise, offset) in specifications.items():
            coco, images, gt = original
            ids, scenes = select_scenes(images, gt, quotas, noise, offset)
            id_set = set(ids)
            subset = {
                **coco,
                "images": [images[i] for i in ids],
                "annotations": [a for a in coco["annotations"] if a["image_id"] in id_set],
            }
            path = staged / "annotations" / f"instances_{group}.json"
            write_json(path, subset)
            for image_id in ids:
                name = images[image_id]["file_name"]
                linked = staged / name
                linked.parent.mkdir(exist_ok=True, parents=True)
                if not linked.exists():
                    os.link(DATA / name, linked)
            manifest["groups"][group] = {
                "source_split": split,
                "scene_ids": scenes,
                "image_ids": ids,
                "annotations_sha256": sha256(path),
            }
        group_scenes = [set(group["scene_ids"]) for group in manifest["groups"].values()]
        if sum(map(len, group_scenes)) != len(set.union(*group_scenes)):
            raise ValueError("短训数据组之间存在重叠场景")
        write_json(staged / "dataset_manifest.json", manifest)
        staged.rename(output)
    return output


def smoke_seconds():
    total = 0.0
    for identity in ("lpi-test-011", "lpi-test-012"):
        path = RUN_ROOT / f"{identity}__img640-short-smoke" / "smoke_summary.json"
        if path.is_file():
            total += read_json(path).get("elapsed_seconds", 0.0)
    return total


def budget_seconds(history):
    recorded_ids = {event["args"][2] for event in history if event["args"][0] == "_train"}
    total = smoke_seconds() + sum(event["seconds"] for event in history)
    # The training child may finish after the controlling process is interrupted.
    for path in RUN_ROOT.glob("lpi-test-*__mnv4-flow-pilot-*/flow_pilot_training.json"):
        fit = read_json(path)
        if fit["status"] == "completed" and fit["id"] not in recorded_ids:
            total += fit["seconds"]
    return total


def gpu_worker(*args, estimate):
    """Share the pilot budget across invocations and stop subprocesses at its deadline."""
    path = cache_file("gpu_budget")
    history = read_json(path) if path.is_file() else []
    remaining = GPU_SECONDS - budget_seconds(history)
    if remaining < estimate:
        raise RuntimeError(f"剩余短训预算 {remaining:.0f}s，当前步骤估计需 {estimate:.0f}s")
    command = [str(PYTHONS["Difdet"]), __file__, *map(str, args)]
    started = time.monotonic()
    with subprocess.Popen(
        command, cwd=ROOT, env={**os.environ, "PYTHONNOUSERSITE": "1"}, start_new_session=True,
    ) as process:
        try:
            code = process.wait(timeout=remaining)
            if code != 0:
                raise subprocess.CalledProcessError(code, command)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        finally:
            history.append({"args": list(map(str, args)), "seconds": time.monotonic() - started})
            write_json(path, history)


def configure(variant, identity):
    _, cfg, _, _ = experiment(SOURCE_EXPERIMENT)
    transport = cfg["MODEL"]["DiffusionDet"]
    transport["TRANSPORT"] = "diffusion" if variant == "diffusion" else "flow_matching"
    if variant != "diffusion":
        transport.update(BOX_RENEWAL=False, ENSEMBLE_MODE="final_only")
    if variant == "time-zero":
        transport["FLOW_T0_PROB"] = 0.1
    if variant == "paired-endpoint":
        transport["FLOW_ENDPOINT_LOSS_WEIGHT"] = 0.1
    cfg["EXPERIMENT"].update(
        ID=identity,
        NAME=run_name(variant),
        DESCRIPTION=f"LPI 框传输 {variant} 独立筛选，固定场景、初始化与迭代预算。",
    )
    cfg["DATASETS"] = {"TRAIN": '("lpi_smoke_train",)', "TEST": '("lpi_smoke_val",)'}
    cfg["SOLVER"].update(
        MAX_ITER=MILESTONES[-1],
        STEPS="()",
        WARMUP_ITERS=110,
        CHECKPOINT_PERIOD=MILESTONES[0],
        CHECKPOINT_RETENTION="all",
    )
    cfg["TEST"]["EVAL_PERIOD"] = MILESTONES[-1]
    cfg["TRAINING_PLOTS"] = {"ENABLED": False}
    return cfg


def fit(variant, identity, data_root):
    from tools.lpi_train import check_environment
    from tools.smoke_lpi import diffusion_train
    from tools.summarize_experiments import safe_refresh

    assert_test_id_available(identity)
    environment = check_environment()
    work = ROOT / ".cache/lpi_smoke" / identity
    work.mkdir(parents=True, exist_ok=False)
    config = work / "config.yaml"
    config.write_text(yaml.safe_dump(configure(variant, identity), allow_unicode=True))
    run = RUN_ROOT / f"{identity}__{run_name(variant)}"
    started = time.monotonic()
    try:
        peak = diffusion_train(config, data_root)
        evidence = {
            "variant": variant,
            "source_experiment": SOURCE_EXPERIMENT,
            "status": "completed",
            "id": identity,
            "config_sha256": sha256(run / "config.yaml"),
            "dataset_manifest_sha256": sha256(data_root / "dataset_manifest.json"),
            "environment": environment,
            "seconds": time.monotonic() - started,
            "peak_memory_mb": peak,
            "initialization": read_json(run / "lpi_initialization.json"),
            "checkpoints": {
                str(step): {"name": weights(run, step).name, "sha256": sha256(weights(run, step))}
                for step in MILESTONES
            },
        }
        write_json(run / "flow_pilot_training.json", evidence)
        write_json(cache_file("train-" + variant), {"run": str(run)})
    finally:
        if run.is_dir():
            safe_refresh(ROOT)


def weights(run, step):
    return run / ("model_final.pth" if step == MILESTONES[-1] else f"model_{step - 1:07d}.pth")


def trained(variant):
    run = Path(read_json(cache_file("train-" + variant))["run"])
    details = read_json(run / "flow_pilot_training.json")
    if details["variant"] != variant or details["status"] != "completed":
        raise ValueError(f"短训未完成或配方不一致：{run}")
    if sha256(run / "config.yaml") != details["config_sha256"]:
        raise ValueError(f"短训冻结配置哈希不一致：{run}")
    return run, details


def shared_training_config(run):
    config = yaml.safe_load((run / "config.yaml").read_text())
    del config["EXPERIMENT"], config["OUTPUT_DIR"]
    options = config["MODEL"]["DiffusionDet"]
    for key in (
        "TRANSPORT", "BOX_RENEWAL", "ENSEMBLE_MODE", "FLOW_T0_PROB",
        "FLOW_ENDPOINT_LOSS_WEIGHT",
    ):
        del options[key]
    return config


def training_sources(run):
    directory = read_json(run / "lpi_preflight.json")["source_snapshot"]["directory"]
    files = read_json(Path(directory) / "source.json")["files"]
    return {
        name: record for name, record in files.items()
        if name.startswith(("diffusiondet/", "detectron2/"))
        or name in {"train_net.py", "tools/lpi_diffusion_train.py", "tools/smoke_lpi.py"}
    }


def equal_fit(variant):
    baseline, reference = trained("diffusion")
    candidate, comparison = trained(variant)
    if reference["dataset_manifest_sha256"] != comparison["dataset_manifest_sha256"]:
        raise ValueError("短训数据不一致")
    if shared_training_config(baseline) != shared_training_config(candidate):
        raise ValueError("配对训练在框传输配方之外存在配置差异")
    if training_sources(baseline) != training_sources(candidate):
        raise ValueError("配对训练的模型或训练入口源码快照不一致")
    for key in ("effective_backbone_state_sha256", "effective_parameter_state_sha256"):
        reference_hash = reference["initialization"].get(key)
        if not reference_hash or reference_hash != comparison["initialization"].get(key):
            raise ValueError(f"配对训练的初始化不相同：{key}")
    return baseline, candidate


def train(variant, identity):
    if not re.fullmatch(r"lpi-test-\d{3}", identity):
        raise ValueError(f"非法短训 ID：{identity}")
    assert_test_id_available(identity)
    if cache_file("train-" + variant).exists():
        raise ValueError(f"此短训配方已完成：{variant}")
    data_root = frozen_data()
    prior = cache_file("train-diffusion")
    measured = trained("diffusion")[1]["seconds"] if prior.is_file() else 0
    estimate = max(1.36 * MILESTONES[-1] + 180, measured * 1.1)
    gpu_worker("_train", variant, identity, data_root, estimate=estimate)


def verified_weights(run, step):
    state = read_json(run / "flow_pilot_training.json")
    path = weights(run, step)
    if sha256(path) != state["checkpoints"][str(step)]["sha256"]:
        raise ValueError(f"短训权重哈希不一致：{path}")
    return path


def export_predictions(run, data_root, split, output, step, nfe=1, proposals=500):
    evidence = read_json(run / "flow_pilot_training.json")
    if sha256(data_root / "dataset_manifest.json") != evidence["dataset_manifest_sha256"]:
        raise ValueError(f"短训数据与预测数据清单不一致：{run}")
    weights_path = verified_weights(run, step)
    config = yaml.safe_load((run / "config.yaml").read_text())
    options = config["MODEL"]["DiffusionDet"]
    options.update(SAMPLE_STEP=nfe, NUM_PROPOSALS=proposals)
    if nfe > 1:
        options.update(DDIM_ETA=0.0, BOX_RENEWAL=False, ENSEMBLE_MODE="final_only")
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True))
    bundle = output / split
    gpu_worker("_predict", config_path, weights_path, data_root, split, bundle, estimate=45 * nfe)
    return bundle


def metrics(data_root, split, bundle, threshold_path, detailed):
    from tools.lpi_common import load_predictions
    from tools.lpi_metrics import (
        build_statistics, calibrate, coco_metrics, compatible_thresholds, counts, false_alarm,
        snr_groups,
    )

    coco, images, gt = load_annotations(data_root, split)
    predictions, manifest = load_predictions(bundle, data_root, split)
    if split == "val":
        thresholds = calibrate(data_root, bundle, threshold_path)
    else:
        thresholds = read_json(threshold_path)
        compatible_thresholds(thresholds, manifest)
    statistics = build_statistics(images, gt, predictions)
    groups = snr_groups(images)
    if not detailed:
        groups = [group for group in groups if group[1] in (None, -10, -8)]
    report = {
        "bundle": str(bundle),
        "thresholds": str(threshold_path),
        "thresholds_sha256": sha256(threshold_path),
        "predictions_sha256": manifest["predictions_sha256"],
        "identity": manifest["identity"],
        "latency_ms": manifest["model_latency_ms"],
        "elapsed_seconds": manifest["elapsed_seconds"],
        "groups": {},
        "background": {},
    }
    for name, snr, ids in groups:
        entry = {"snr_db": snr}
        if detailed or snr is None:
            entry["coco"] = coco_metrics(coco, predictions, ids)
        for op, point in thresholds["operating_points"].items():
            threshold = point["threshold"]
            if threshold is None:
                entry[op] = {"threshold": None}
                continue
            matched = counts(statistics, ids, threshold)
            positive_predictions = matched["TP_obj"] + matched["FP_obj"]
            precision = matched["TP_obj"] / positive_predictions if positive_predictions else None
            entry[op] = {**matched, "Precision": precision, "threshold": threshold}
        report["groups"][name] = entry
    for op, point in thresholds["operating_points"].items():
        threshold = point["threshold"]
        report["background"][op] = (
            false_alarm(statistics, images, threshold) if threshold is not None else None
        )
    return report


def gate(baseline, candidate, *, confirm_background=False):
    reference = baseline["groups"]
    proposed = candidate["groups"]
    ap = {
        key: round(
            100 * (proposed["overall"]["coco"]["all"][key] - reference["overall"]["coco"]["all"][key]),
            10,
        )
        for key in ("AP", "AP75")
    }
    low_snr_pd = {
        group: round(100 * (proposed[group]["f1"]["Pd"] - reference[group]["f1"]["Pd"]), 10)
        for group in ("snr_-10", "snr_-8")
    }
    p95_ratio = candidate["latency_ms"]["p95"] / baseline["latency_ms"]["p95"]
    checks = {
        "overall_ap": ap["AP"] >= 0.5,
        "ap75": ap["AP75"] >= -1.0,
        "low_snr_pd": min(low_snr_pd.values()) >= -2.0,
        "p95_latency": p95_ratio <= 1.05,
    }
    background = {}
    if confirm_background:
        for op in ("f1", "low_fa"):
            reference_window = baseline["background"][op]
            proposed_window = candidate["background"][op]
            delta = proposed_window["FP_win"] - reference_window["FP_win"] if (
                proposed_window is not None and reference_window is not None
            ) else None
            background[op] = delta
            checks[f"background_{op}"] = delta is not None and delta <= 1
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "delta_ap_pp": ap,
        "delta_low_snr_pd_pp": low_snr_pd,
        "p95_ratio": p95_ratio,
        "delta_background_windows": background,
    }


def write_results(path, result):
    from tools.summarize_experiments import safe_refresh

    write_json(path, result)
    safe_refresh(ROOT)
    print(f"{result['phase']} {result['variant']}: {result['gate']}", flush=True)
    print(f"短训证据：{path}", flush=True)


def tune(variant):
    pointer = cache_file("tune-" + variant)
    if pointer.exists() or cache_file("confirm_selection").exists():
        raise ValueError("此配方已完成调参评价，或确认人选已锁定")
    baseline, candidate = equal_fit(variant)
    data_root = frozen_data()
    output = candidate / "evaluations" / timestamp()
    output.mkdir(parents=True, exist_ok=False)
    settings = ((440, 1, 500), (1320, 1, 500), (1320, 2, 500), (1320, 3, 500), (1320, 1, 128))
    comparisons = {}
    prior = load_tuning("flow")["comparisons"] if variant != "flow" else {}
    for step, nfe, proposals in settings:
        key = f"{step}iter-{nfe}nfe-{proposals}boxes"
        detailed = (step, nfe, proposals) == (1320, 1, 500)
        pair = {}
        for label, run in (("diffusion", baseline), ("candidate", candidate)):
            arm = output / key / label
            if label == "diffusion" and prior:
                from tools.lpi_common import load_predictions, prediction_identity

                cached = prior[key][label]
                bundle = Path(cached["bundle"])
                expected_identity = prediction_identity(
                    bundle.parent / "config.yaml", verified_weights(run, step), data_root, "val",
                )
                load_predictions(bundle, data_root, "val", expected_identity)
                pair[label] = cached
                continue
            bundle = export_predictions(run, data_root, "val", arm, step, nfe, proposals)
            pair[label] = metrics(data_root, "val", bundle, arm / "thresholds.json", detailed)
        comparisons[key] = pair
    primary = comparisons["1320iter-1nfe-500boxes"]
    result = {
        "phase": "tune",
        "variant": variant,
        "baseline_run": str(baseline),
        "candidate_run": str(candidate),
        "comparisons": comparisons,
        "gate": gate(primary["diffusion"], primary["candidate"]),
    }
    path = output / "flow_pilot.json"
    write_results(path, result)
    write_json(pointer, {"result": str(path)})


def load_tuning(variant):
    return read_json(read_json(cache_file("tune-" + variant))["result"])


def redesign(variant, identity):
    if cache_file("confirm_selection").exists():
        raise ValueError("已锁定确认人选，本轮停止重设计")
    previous = CANDIDATES[:CANDIDATES.index(variant)]
    if any(load_tuning(earlier)["gate"]["passed"] for earlier in previous):
        raise ValueError("前序配方已通过调参门，应进入留出确认")
    train(variant, identity)


def confirm(variant):
    from tools.lpi_common import load_predictions
    from tools.lpi_flow_bootstrap import paired_intervals

    tuning = load_tuning(variant)
    if not tuning["gate"]["passed"]:
        raise ValueError("候选未通过单步调参门")
    if cache_file("confirm_result").exists():
        raise ValueError("本轮已经完成留出确认")
    prior = cache_file("confirm_selection")
    if prior.exists() and read_json(prior)["variant"] != variant:
        raise ValueError("留出确认已经锁定其他候选")
    baseline, candidate = equal_fit(variant)
    data_root = frozen_data()
    if not prior.exists():
        write_json(prior, {"variant": variant})
    output = candidate / "evaluations" / timestamp()
    output.mkdir(parents=True, exist_ok=False)
    primary = tuning["comparisons"]["1320iter-1nfe-500boxes"]
    reports, predictions = {}, {}
    for label, run in (("diffusion", baseline), ("candidate", candidate)):
        threshold_path = Path(primary[label]["thresholds"])
        if sha256(threshold_path) != primary[label]["thresholds_sha256"]:
            raise ValueError(f"已冻结的调参工作点文件发生变化：{threshold_path}")
        arm = output / label
        bundle = export_predictions(run, data_root, "val_confirm", arm, MILESTONES[-1])
        reports[label] = metrics(data_root, "val_confirm", bundle, threshold_path, detailed=True)
        predictions[label], _ = load_predictions(bundle, data_root, "val_confirm")
    coco, images, gt = load_annotations(data_root, "val_confirm")
    intervals = paired_intervals(
        coco, images, gt, predictions["diffusion"], predictions["candidate"],
        reports["diffusion"]["groups"]["overall"]["f1"]["threshold"],
        reports["candidate"]["groups"]["overall"]["f1"]["threshold"],
    )
    result = {
        "phase": "confirm",
        "variant": variant,
        "baseline_run": str(baseline),
        "candidate_run": str(candidate),
        "comparison": reports,
        "paired_scene_intervals": intervals,
        "gate": gate(reports["diffusion"], reports["candidate"], confirm_background=True),
    }
    path = output / "flow_pilot.json"
    write_results(path, result)
    write_json(cache_file("confirm_result"), {"result": str(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="{train,tune,redesign,confirm}")
    fit_parser = commands.add_parser("train", help="训练原始扩散和首版 Flow")
    fit_parser.add_argument("--only", choices=("diffusion", "flow"))
    fit_parser.add_argument("--test-id")
    tune_parser = commands.add_parser("tune", help="在冻结的 val 调参子集比较")
    tune_parser.add_argument("--variant", choices=CANDIDATES, default="flow")
    redesign_parser = commands.add_parser("redesign", help="训练一个预登记的单变量变体")
    redesign_parser.add_argument("--variant", choices=CANDIDATES[1:], required=True)
    redesign_parser.add_argument("--test-id")
    confirm_parser = commands.add_parser("confirm", help="仅在候选晋级后评价 val 留出子集")
    confirm_parser.add_argument("--variant", choices=CANDIDATES, required=True)
    worker = commands.add_parser("_train")
    worker.add_argument("variant", choices=TEST_IDS)
    worker.add_argument("identity")
    worker.add_argument("data_root", type=Path)
    prediction = commands.add_parser("_predict")
    prediction.add_argument("config", type=Path)
    prediction.add_argument("weights", type=Path)
    prediction.add_argument("data_root", type=Path)
    prediction.add_argument("split", choices=("val", "val_confirm"))
    prediction.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command in {"tune", "confirm"}:
        python = PYTHONS["Difdet"]
        in_difdet = (
            Path(sys.executable).absolute() == python
            or Path(sys.prefix).resolve() == python.parent.parent.resolve()
        )
        if not in_difdet:
            os.execve(
                str(python), [str(python), __file__, *sys.argv[1:]],
                {**os.environ, "PYTHONNOUSERSITE": "1"},
            )
    if args.command == "_train":
        fit(args.variant, args.identity, args.data_root)
        return
    if args.command == "_predict":
        from tools.lpi_predict import predict

        predict(args.config, args.weights, args.data_root, args.split, args.output, timings=True)
        return

    PILOT_ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / ".cache/lpi_gpu.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "train":
            if args.test_id and not args.only:
                parser.error("--test-id 需与 --only 一起设置")
            variants = (args.only,) if args.only else ("diffusion", "flow")
            for variant in variants:
                if args.only is None and cache_file("train-" + variant).is_file():
                    run, _ = trained(variant)
                    print(f"保留已完成的配对训练：{run}", flush=True)
                    continue
                train(variant, args.test_id or TEST_IDS[variant])
        elif args.command == "redesign":
            redesign(args.variant, args.test_id or TEST_IDS[args.variant])
        elif args.command == "tune":
            tune(args.variant)
        else:
            confirm(args.variant)


if __name__ == "__main__":
    main()
