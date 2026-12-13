"""新建一对小样本热启动实验，比较不同训练长度下背景校正的增量。"""
import argparse
from datetime import datetime, timezone
import json
import re
import time

import numpy as np
import torch

from tools.lpi_common import git_state
from tools.lpi_metrics import build_statistics, select_thresholds
from tools.lpi_train import check_environment
from .axis import timings
from .data import CACHE, file_hash, load, read_json, write_json, digest
from .model import PROTOCOL, correct, pixels
from .run import RUNS, detector, predict, snapshot

SPEC = PROTOCOL.with_name("adapt-protocol.json")
SETTINGS = read_json(SPEC)
EXTENSION = SPEC.with_name("frequency-adapt-protocol.json")


def destination(study):
    if not re.fullmatch(r"adapt-test-\d{3}", study):
        raise ValueError("使用新的 adapt-test-三位编号")
    return RUNS / f"{study}__axis-adaptation"


def batch_items(images, rows, arm):
    from detectron2.structures import Boxes, Instances

    batch = []
    for image, r in zip(correct(images, arm), rows, strict=True):
        inst = Instances(image.shape)
        inst.gt_classes = torch.tensor([a["category_id"] - 1 for a in r["labels"]], dtype=torch.long)
        boxes = torch.tensor([a["bbox"] for a in r["labels"]], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        inst.gt_boxes = Boxes(boxes)
        batch.append(dict(image=image.expand(3, -1, -1).contiguous(), instances=inst,
                          height=image.shape[0], width=image.shape[1]))
    return batch


def train_epoch(model, optimizer, images, rows, order, arm, cfg, start):
    losses = []
    for step, ids in enumerate(order, start + 1):
        rate = min(1., .01 + .99 * (step - 1) / cfg["warmup_steps"])
        rate *= cfg["gamma"] ** sum(step > m for m in cfg["milestones"])
        optimizer.param_groups[0]["lr"] = cfg["lr"] * rate
        batch = batch_items(images[ids].cuda().float(), [rows[i] for i in ids], arm)
        optimizer.zero_grad(set_to_none=True)
        loss = sum(model(batch).values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 50 == 0:
            print(f"step={step} loss={losses[-1]:.5f} lr={optimizer.param_groups[0]['lr']:.7g}", flush=True)
    return losses


def train(folder, arm, rows, images, order, cfg=SETTINGS):
    from detectron2.utils.env import seed_all_rng
    from detectron2.utils.events import EventStorage

    folder.mkdir()
    model, source = detector(cfg["source"])
    model.train()
    seed_all_rng(cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    write_json(folder / "start.json", dict(arm=arm, source=source, order=digest(order.tolist()),
                                          seed=cfg["seed"], config=cfg))
    started = time.monotonic()
    weights = {}
    with EventStorage() as events, (folder / "epochs.jsonl").open("x") as log:
        for epoch, batches in enumerate(order, 1):
            losses = train_epoch(model, opt, images, rows, batches, arm, cfg, (epoch-1) * len(batches))
            events.step()
            if epoch in cfg["epochs"]:
                path = folder / f"epoch-{epoch}.pth"
                torch.save(model.state_dict(), path)
                weights[str(epoch)] = file_hash(path)
            print(json.dumps(dict(epoch=epoch, step=epoch * len(batches), losses=losses,
                                  seconds=time.monotonic()-started)), file=log, flush=True)
            print(arm, epoch, round(np.mean(losses), 4), round(time.monotonic()-started, 2), flush=True)
    write_json(folder / "weights.json", weights)


def evaluate(root, base, epoch, cfg=SETTINGS):
    model, source = detector(cfg["source"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = root / "evaluations" / stamp
    out.mkdir(parents=True)
    cal = load(base / "cal")
    gt = {r["id"]: r["labels"] for r in cal}
    thresholds, times, weights = {}, {}, {}
    for split in ("cal", "confirm"):
        rows = cal if split == "cal" else load(base / split)
        for arm in cfg["arms"]:
            path = root / arm / f"epoch-{epoch}.pth"
            weights[arm] = file_hash(path)
            if weights[arm] != read_json(root / arm / "weights.json")[str(epoch)]:
                raise ValueError("权重变动")
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            torch.cuda.reset_peak_memory_stats()
            pred, ms = predict(model, None, arm, rows, base / split, out / f"{arm}-{split}.jsonl", None)
            if split == "cal":
                thresholds[arm] = select_thresholds(build_statistics(gt, gt, pred))[0]
            else:
                times[arm] = timings(ms)
            print(epoch, arm, split, flush=True)
        if split == "cal":
            write_json(out / "thresholds.json", thresholds)
    write_json(out / "detector.json", dict(source=source, epoch=epoch, weights=weights))
    write_json(out / "timing.json", times)
    write_json(out / "hashes.json", {p.name: file_hash(p) for p in out.iterdir() if p.is_file()})


def run(study, reference=None):
    cfg = dict(SETTINGS, arms=[read_json(EXTENSION)["candidate"]]) if reference else SETTINGS
    env = check_environment()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    start = time.monotonic()
    base = CACHE / cfg["train"]
    val = CACHE / cfg["evaluation"]
    rows = load(base / "train")
    total = cfg["steps_per_epoch"] * cfg["batch"]
    if len(rows) != total:
        raise ValueError("训练集与每轮预算不一致")
    root = destination(study)
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    write_json(root / "start.json", dict(study=study, environment=env, git=git_state(), reference=reference,
                                         extension=file_hash(EXTENSION) if reference else None,
                                         protocol=file_hash(SPEC), data=read_json(base / "manifest.json"),
                                         evaluation=read_json(val / "manifest.json")))
    images = torch.stack([pixels(base / "train" / r["file_name"]).byte() for r in rows])
    rng = np.random.default_rng(cfg["seed"])
    order = np.array([rng.permutation(total).reshape(-1, cfg["batch"]) for _ in range(max(cfg["epochs"]))])
    if reference:
        old = read_json(destination(reference) / "raw/start.json")
        if old["config"] != SETTINGS or old["order"] != digest(order.tolist()):
            raise ValueError("原图对照的预算或批序不同")
    for arm in cfg["arms"]:
        train(root / arm, arm, rows, images, order, cfg)
    del images
    for epoch in cfg["epochs"]:
        evaluate(root, val, epoch, cfg)
    write_json(root / "finished.json", {"seconds": time.monotonic()-start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--reference", help="复用已完成的原图对照，只训练频率单轴")
    args = parser.parse_args()
    run(args.study, args.reference)
