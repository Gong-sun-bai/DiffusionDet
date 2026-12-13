"""独立研究入口。三个前端用 CPU 并行拟合，一张 GPU 逐图评价冻结检测器。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import re
import shutil
import time

import numpy as np
import torch

from tools.lpi_common import git_state
from tools.lpi_metrics import build_statistics, select_thresholds
from tools.lpi_predict import diffusion_config
from tools.lpi_train import check_environment
from .data import CACHE, REPOSITORY, SIZES, load, read_json, write_json, file_hash
from .model import PLAN, PROTOCOL, Background, correct, fit, pixels, training_data

RUNS = REPOSITORY / "runs/paired_bg"
LEARNED = ("mix", "twin", "free")


def run_root(study):
    if not re.fullmatch(r"bg-test-\d{3}", study):
        raise ValueError("使用新的 bg-test-三位编号")
    return RUNS / f"{study}__paired-background"


def arms(stage):
    seeds = PLAN["seeds"][:1] if stage == "short" else PLAN["seeds"]
    for arm in PLAN["arms"]:
        for seed in seeds if arm in LEARNED else [None]:
            yield arm, seed, f"{arm}-{seed}" if seed else arm


def snapshot(root):
    src = root / "snapshot"
    files = [*sorted(PROTOCOL.parent.glob("*protocol.json")), *sorted(Path(__file__).parent.glob("*.py"))]
    for name in ("dataser_process/lpi_sim", "diffusiondet", "detectron2"):
        files.extend(sorted((REPOSITORY / name).rglob("*.py")))
    files.extend((REPOSITORY / "tools").glob("lpi_*.py"))
    files.append(REPOSITORY / "dataser_process/configs/lpi5_v1.yaml")
    files.extend((REPOSITORY / "configs").rglob("*.yaml"))
    for path in files:
        dest = src / path.relative_to(REPOSITORY)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    write_json(root / "source.json", {str(p.relative_to(src)): file_hash(p)
                                      for p in src.rglob("*") if p.is_file()})


def train_one(data, arm, seed, epochs, folder):
    torch.set_num_threads(1)
    started = time.monotonic()
    folder.mkdir()
    history = fit(data, arm, seed, epochs, folder)
    record = dict(seed=seed, arm=arm, epochs=epochs, loss=history,
                  sha256=file_hash(folder / "final.pth"), seconds=time.monotonic() - started)
    write_json(folder / "trained.json", record)
    print(arm, seed, round(history[0], 4), "->", round(history[-1], 4), flush=True)


def detector(identity):
    from detectron2.modeling import build_model
    run, = (REPOSITORY / "runs/lpi").glob(identity + "__*")
    weights = run / "model_best.pth"
    config = run / "config.yaml"
    cfg = diffusion_config(config, weights)
    if cfg.EXPERIMENT.ID != identity:
        raise ValueError("检测器身份不匹配")
    model = build_model(cfg)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"])
    return model.eval(), dict(experiment=identity, config=file_hash(config),
                              best=file_hash(weights), parameters=sum(p.numel() for p in model.parameters()))


def load_frontend(folder, arm):
    if arm in LEARNED:
        model = Background(free=arm == "free")
        weights = folder / "final.pth"
        if file_hash(weights) != read_json(folder / "trained.json")["sha256"]:
            raise ValueError("前端权重发生变化")
        model.load_state_dict(torch.load(weights, weights_only=True))
        return model.eval().cuda()


@torch.inference_mode()
def predict(model, frontend, arm, images, folder, dest, white_level, *, transform=None):
    from detectron2.utils.env import seed_all_rng
    output = {}
    latency = []
    before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with dest.open("x") as stream:
        for row in images:
            i = row["id"]
            x = pixels(folder / row["file_name"])[None].cuda()
            msg = f"{PLAN['inference_seed']}:{folder.name}:{i}"
            seed_all_rng(int.from_bytes(hashlib.sha256(msg.encode()).digest()[:4], "big"))
            before.record()
            calibrated = transform(x) if transform else correct(x, arm, frontend, white_level)
            item = dict(image=calibrated.expand(3, -1, -1).contiguous(), height=640, width=640)
            result = model([item])[0]["instances"]
            after.record()
            result = result.to("cpu")
            after.synchronize()
            latency.append(before.elapsed_time(after))
            boxes = result.pred_boxes.tensor
            boxes[:, 2:] -= boxes[:, :2]
            order = torch.argsort(result.scores, descending=True, stable=True)[:100]
            output[i] = [dict(category_id=k+1, bbox=b, score=s) for k, b, s in zip(
                result.pred_classes[order].tolist(), boxes[order].tolist(), result.scores[order].tolist())]
            stream.write(json.dumps([i, output[i]], separators=(",", ":"), allow_nan=False) + "\n")
    return output, latency


def evaluate(root, stage, identity):
    model, info = detector(identity)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = root / "evaluations" / stamp
    out.mkdir(parents=True)
    split = list(SIZES[stage])[-1]
    base = CACHE / stage
    calibration = load(base / "cal")
    white_level = float(np.median([pixels(base / "cal" / r["file_name"]).median().item()
                                   for r in calibration if not r["labels"]]))
    info.update(white_level=white_level, stage=stage, split=split)
    write_json(out / "detector.json", info)
    # 所有工作点冻结后才读取独立评价集。主表用 raw 的共同阈值。
    thresholds = {}
    for arm, seed, name in arms(stage):
        pred, _ = predict(model, load_frontend(root / name, arm), arm, calibration, base / "cal",
                          out / f"{name}-cal.jsonl", white_level)
        gt = {r["id"]: r["labels"] for r in calibration}
        thresholds[name] = select_thresholds(build_statistics(gt, gt, pred))[0]
    write_json(out / "thresholds.json", thresholds)
    print("cal", {k: v["f1"]["threshold"] for k, v in thresholds.items()}, flush=True)
    rows = load(base / split)
    times = {}
    for arm, seed, name in arms(stage):
        torch.cuda.reset_peak_memory_stats()
        _, ms = predict(model, load_frontend(root / name, arm), arm, rows, base / split,
                        out / f"{name}-{split}.jsonl", white_level)
        times[name] = dict(p50_ms=float(np.median(ms[30:])), p95_ms=float(np.percentile(ms[30:], 95)),
                           peak_bytes=torch.cuda.max_memory_allocated())
        print(split, name, times[name], flush=True)
    write_json(out / "timing.json", times)
    write_json(out / "hashes.json", {p.name: file_hash(p) for p in out.iterdir() if p.is_file()})
    print(out, flush=True)


def run(study, stage, workers):
    base = CACHE / stage
    study_root = run_root(study)
    root = study_root / stage
    stages = list(SIZES)
    if stage != stages[0]:
        prev = study_root / stages[stages.index(stage)-1]
        decision = read_json(prev / "decision.json")
        if not decision["advance"] or decision["protocol"] != file_hash(PROTOCOL):
            raise ValueError("上阶段未通过或方案已改动")
    started = time.monotonic()
    env = check_environment()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = training_data(base / "train", load(base / "train"))
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    shutil.copyfile(base / "manifest.json", root / "data.json")
    write_json(root / "start.json", dict(git=git_state(), environment=env,
                                         protocol=file_hash(PROTOCOL), stage=stage, study=study))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        tasks = [pool.submit(train_one, data, arm, seed, PLAN["epochs"][stage], root / name)
                 for arm, seed, name in arms(stage) if arm in LEARNED]
        for task in tasks:
            task.result()
    evaluate(root, stage, PLAN["detector"])
    if stage == "full":
        evaluate(root, stage, PLAN["transfer_detector"])
    write_json(root / "finished.json", {"seconds": time.monotonic() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=SIZES)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.study, args.stage, args.workers)
