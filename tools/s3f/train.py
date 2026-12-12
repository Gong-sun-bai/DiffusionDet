"""One isolated run. Config, paired stream and starting weights are auditable per seed."""

import hashlib
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
from PIL import Image
import torch
from detectron2.structures import Boxes, Instances
from train_net import (
    Trainer,
    add_diffusiondet_config,
    add_model_ema_configs,
    add_mobilenetv4_config,
    build_model,
    get_cfg,
)
from .data import ROOT, digest, file_hash, load_split, read_json, write_json

SEEDS = (40244023, 40244024, 40244025)
ARMS = {
    "flow": {},
    "ddim": {},
    "roi": {"PAIR": "roi"},
    "support": {"PAIR": "support"},
    "exclusive": {"PAIR": "exclusive"},
    "shuffle": {"PAIR": "shuffle"},
    "snr": {"QUALITY": "aux"},
    "film": {"QUALITY": "film"},
    "mask": {"MASK_WEIGHT": 0.25},
    "window": {"FA_WEIGHT": 0.10},
    "rank": {"RANK_WEIGHT": 0.25},
    "dual": {"FA_WEIGHT": 0.10, "RANK_WEIGHT": 0.25},
    "paired_risk": {"PAIR": "exclusive", "FA_WEIGHT": 0.10, "RANK_WEIGHT": 0.25},
    "paired_film": {"PAIR": "exclusive", "QUALITY": "film"},
}
# image batch, epochs, LR, warm-up, proposals, stages
BUDGET = {
    "cpu": (6, 8, 0.00020, 24, 24, 2),
    "pilot": (12, 12, 0.0000336, 96, 500, 6),
    "full": (24, 200, 0.0000336, 1042, 500, 6),
}


def config(profile, arm, seed, device, training=True):
    cfg = get_cfg()
    add_diffusiondet_config(cfg)
    add_mobilenetv4_config(cfg)
    add_model_ema_configs(cfg)
    ref = "lpi-002" if arm == "ddim" else "lpi-004"
    cfg.merge_from_file(str(ROOT / "configs/experiments/lpi" / (ref + ".yaml")))
    cfg.SEED = seed
    cfg.EXPERIMENT.ID = f"s3f-{profile}-{arm}-{seed}"
    cfg.EXPERIMENT.NAME = cfg.EXPERIMENT.ID
    cfg.EXPERIMENT.DESCRIPTION = "Independent synthetic scene ablation"
    cfg.DATASETS.TRAIN = ()
    cfg.DATASETS.TEST = ()
    cfg.MODEL.DEVICE = device
    cfg.MODEL.TIMM.PRETRAINED = training
    batch, epochs, lr, warmup, proposals, heads = BUDGET[profile]
    cfg.SOLVER.IMS_PER_BATCH = batch
    cfg.SOLVER.BASE_LR = lr
    cfg.SOLVER.MAX_ITER = (
        epochs * {"cpu": 240, "pilot": 1152, "full": 39600}[profile] // batch
    )
    cfg.SOLVER.WARMUP_ITERS = warmup
    cfg.SOLVER.STEPS = (
        tuple(int(cfg.SOLVER.MAX_ITER * f) for f in (0.7, 0.9))
        if profile == "full"
        else ()
    )
    d = cfg.MODEL.DiffusionDet
    d.NUM_HEADS = heads
    d.NUM_PROPOSALS = proposals
    if profile == "cpu":
        cfg.INPUT.MIN_SIZE_TRAIN = (160,)
        cfg.INPUT.MAX_SIZE_TRAIN = cfg.INPUT.MIN_SIZE_TEST = cfg.INPUT.MAX_SIZE_TEST = (
            160
        )
    d.S3F.ENABLED = bool(ARMS[arm])
    for key, value in ARMS[arm].items():
        setattr(d.S3F, key, value)
    cfg.freeze()
    return cfg


def stream(rows, batch, seed, epochs):
    """All arms see each image once per epoch. Round-robin matching crosses SNR halves."""
    groups = defaultdict(list)
    empty = []
    for r in rows:
        if r["labels"]:
            groups[r["scene_id"]].append(r)
        else:
            empty.append(r)
    groups = [sorted(g, key=lambda r: r["snr_db"]) for g in groups.values()]
    h = len(groups[0]) // 2
    if (
        not h
        or any(len(g) != 2 * h for g in groups)
        or len(rows) % batch
        or len(empty) * 6 != len(rows)
    ):
        raise ValueError("Unexpected data balance")
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(empty)
        cursor = 0
        for k in range(h):
            rng.shuffle(groups)
            offset = 0
            while offset < len(groups):
                negatives = (0 if offset % 5 == 0 else 2) if batch == 6 else batch // 6
                pairs = (batch - negatives) // 2
                items = []
                for g in groups[offset : offset + pairs]:
                    items.extend([g[k], g[h + (k + epoch) % h]])
                items.extend(empty[cursor : cursor + negatives])
                if len(items) != batch:
                    raise ValueError("Incomplete minibatch")
                yield items
                offset += pairs
                cursor += negatives
        assert cursor == len(empty)


def sample(folder, r, training=False, needs_mask=False):
    with Image.open(folder / r["file_name"]) as im:
        pixels = torch.from_numpy(np.array(im)).float()
    size = pixels.shape
    item = dict(image=pixels.expand(3, -1, -1), height=size[0], width=size[1])
    if not training:
        return item
    labels = sorted(r["labels"], key=lambda a: a["component"])
    inst = Instances(size)
    inst.gt_classes = torch.tensor(
        [a["category_id"] - 1 for a in labels], dtype=torch.long
    )
    boxes = torch.tensor([a["bbox"] for a in labels], dtype=torch.float32).reshape(
        -1, 4
    )
    boxes[:, 2:] += boxes[:, :2]
    inst.gt_boxes = Boxes(boxes)
    item.update(
        instances=inst,
        scene_id=r["scene_id"],
        snr_db=r["snr_db"],
        components=[(a["component"], a["category_id"], a["bbox"]) for a in labels],
    )
    if needs_mask:
        item["support"] = (
            torch.from_numpy(
                np.load(folder / (r["scene_id"] + ".npy"), allow_pickle=False)
            )
            if labels
            else torch.empty((0, size[0] // 4, size[1] // 4), dtype=torch.bool)
        )
    return item


def initial_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if k.startswith(("backbone.", "head.")):
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train(base, out, profile, arm, seed, device, resume=False):
    if profile != "cpu" and (
        device != "cuda" or torch.cuda.mem_get_info()[0] < 20 * 1024**3
    ):
        raise RuntimeError("Pilot/full require a separate GPU with 20 GiB free memory")
    cfg = config(profile, arm, seed, device)
    s = cfg.SOLVER
    rows = load_split(base, profile, "train")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(cfg).train()
    init = initial_hash(model)
    opt = Trainer.build_optimizer(cfg, model)
    # Keep proposal draws paired despite differences in the auxiliary modules' constructors.
    torch.manual_seed(seed + 1)
    params = dict(
        profile=profile,
        arm=arm,
        seed=seed,
        initial=init,
        data=file_hash(base / "manifest.json"),
        config=digest(cfg.dump()),
        params=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__),
        device=device,
        steps=s.MAX_ITER,
        batch=s.IMS_PER_BATCH,
    )
    latest = out / "latest.pth"
    start = 0
    if resume:
        if (out / "trained.json").exists() or read_json(out / "start.json") != params:
            raise ValueError("Training complete or mismatched resume")
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["params"] != params:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        start = state["step"]
        del state
    else:
        out.mkdir(exist_ok=False, parents=True)
        (out / "config.yaml").write_text(cfg.dump())
        write_json(out / "start.json", params)
    need = cfg.MODEL.DiffusionDet.S3F
    needs_mask = need.MASK_WEIGHT or need.PAIR in {"support", "exclusive", "shuffle"}
    order = hashlib.sha256()
    t0 = time.monotonic()
    stream_iter = stream(rows, s.IMS_PER_BATCH, seed, BUDGET[profile][1])
    with (out / "trace.jsonl").open("a") as log:
        for step, items in enumerate(stream_iter, 1):
            order.update(digest([r["id"] for r in items]).encode())
            if step <= start:
                continue
            factor = min(
                1.0, 0.01 + 0.99 * (step - 1) / s.WARMUP_ITERS
            ) * s.GAMMA ** sum(step > m for m in s.STEPS)
            for g in opt.param_groups:
                g.setdefault("base_rate", g["lr"])
                g["lr"] = g["base_rate"] * factor
            batch = [sample(base / "train", r, True, needs_mask) for r in items]
            opt.zero_grad(set_to_none=True)
            losses = model(batch)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at {step}")
            loss.backward()
            opt.step()
            if step == 1 or step % 20 == 0 or step == s.MAX_ITER:
                entry = dict(
                    step=step,
                    seconds=time.monotonic() - t0,
                    from_step=start,
                    loss=float(loss.detach()),
                    **{k: float(v.detach()) for k, v in losses.items()},
                )
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
            if (profile == "full" and step % s.CHECKPOINT_PERIOD == 0) or (
                profile == "pilot" and step % 384 == 0
            ):
                tmp = latest.with_suffix(".tmp")
                torch.save(
                    dict(
                        params=params,
                        step=step,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                    tmp,
                )
                os.replace(tmp, latest)
    if step != s.MAX_ITER:
        raise RuntimeError("Training budget mismatch")
    torch.save(model.state_dict(), out / "final.pth")
    write_json(
        out / "trained.json",
        dict(**params, stream=order.hexdigest(), weights=file_hash(out / "final.pth")),
    )
