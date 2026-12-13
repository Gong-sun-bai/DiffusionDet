"""先分场景，再用同一份白噪声生成观测与训练教师。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from PIL import Image
from scipy.signal import lfilter

from dataser_process.lpi_sim.common import (
    REPOSITORY, digest, file_hash, load_config, read_json, seed_for, write_json,
)
from dataser_process.lpi_sim.planning import plan_jobs
from dataser_process.lpi_sim.signals import parameters, waveform
from dataser_process.lpi_sim.time_frequency import Spectrogram, box_overlap, energy_bbox

CONFIG = REPOSITORY / "dataser_process/configs/lpi5_v1.yaml"
CACHE = REPOSITORY / ".cache/paired_bg"
# 每项为独立含信号场景数、每个背景族的独立空窗数。校准只用白噪声。
SIZES = {
    "short": {"train": (150, 20), "cal": (60, 120), "screen": (90, 60)},
    "medium": {"train": (600, 75), "cal": (120, 360), "confirm": (240, 240)},
    "full": {"train": (3600, 400), "cal": (300, 990), "test": (600, 1000)},
}
BASE = (("white", 6), ("white", -10))
SHIFT = (("white", -14), ("color", -10), ("color", -14), ("burst", -10))
FAMILIES = ("white", "color", "burst")
SEED = 2026121307


def jobs(stage, split):
    n, b = SIZES[stage][split]
    cfg = load_config(CONFIG)
    cfg["seed"] = seed_for(SEED, stage, split)
    families = ("white",) if split == "cal" else FAMILIES
    if split in ("confirm", "test"):
        families += ("mixed",)
    for counts in cfg["splits"].values():
        counts.update(scenes=0, negatives=0)
    cfg["splits"]["train"].update(scenes=n, negatives=len(families) * b)
    for i, job in enumerate(plan_jobs(cfg)):
        scene = f"bg-{stage}-{split}-{i:06d}"
        if not job["classes"]:
            views = [(families[(i - n) // b], None)]
        elif split == "train":
            snr = (-10, -6, 0, 6)[i % 4]
            views = [(family, snr) for family in families]
        elif split == "cal":
            views = BASE
        else:
            views = BASE + SHIFT
            if "mixed" in families:
                views += (("mixed", -14),)
        yield cfg, dict(job, scene_id=scene, views=views, offset=10 * i + 1)


def scene_targets(cfg, job, tf):
    for attempt in range(cfg["annotation"]["max_attempts"]):
        params = parameters(cfg, job, attempt)
        if job["force_overlap"]:
            rng = np.random.default_rng(seed_for(cfg["seed"], job["scene_id"], attempt))
            i, j = rng.choice(len(params), 2, replace=False)
            a, b = sorted((params[i], params[j]), key=lambda p: -p["length"])
            b.update(start=a["start"], fc_hz=a["fc_hz"])
        waves = [waveform(p, cfg) for p in params]
        boxes = [energy_bbox(tf.power(w), cfg) for w in waves]
        overlap = max((box_overlap(x, y) for x, y in combinations(boxes, 2)), default=0.)
        if not job["force_overlap"] or overlap >= cfg["annotation"]["overlap_min"]:
            return params, waves, boxes, overlap
    raise ValueError(job["scene_id"])


def background(z, rng, family, split):
    # 训练时谱峰位置随机。独立确认和终测使用更强的偏移。
    y = z
    hard = split in ("confirm", "test")
    if family in ("color", "mixed"):
        rho = rng.uniform(.25, .75) if split == "train" else (.85 if hard else .65)
        phase = 0. if split == "screen" else rng.uniform(-np.pi, np.pi)
        y = lfilter([1.], [1., -rho * np.exp(1j * phase)], y)
    if family in ("burst", "mixed"):
        scale = rng.uniform(5., 15.) if split == "train" else (20. if hard else 12.)
        y = y * np.where(rng.random(len(z)) < .004, scale, 1.)
    return y / np.sqrt(np.mean(np.abs(y) ** 2))


def axes(delta):
    """加性最小二乘投影。两条曲线分别去均值，公共偏移只记一次。"""
    mean = delta.mean()
    return np.stack([delta.mean(1) - mean, delta.mean(0) - mean]), mean


def generate(item, folder, split):
    cfg, job = item
    tf = Spectrogram(cfg)
    scene = job["scene_id"]
    params, waves, boxes, overlap = scene_targets(cfg, job, tf)

    def gray(x):
        return tf.render(tf.power(x, agc=True))[0][:, :, 0]

    rows = []
    for j, (family, snr) in enumerate(job["views"]):
        seed = seed_for(SEED, scene, family, snr)
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(tf.n) + 1j * rng.standard_normal(tf.n)
        z /= np.sqrt(np.mean(np.abs(z) ** 2))
        y = background(z, rng, family, split) if family != "white" else z
        signal = np.zeros_like(y)
        for w, p in zip(waves, params):
            active = slice(p["start"], p["start"] + p["length"])
            power = np.mean(abs(y[active]) ** 2) / np.mean(abs(w[active]) ** 2)
            signal += w * np.sqrt(power * 10 ** (snr / 10))
        x = gray(y + signal)
        idx = job["offset"] + j
        path = folder / f"{idx:07d}.png"
        Image.fromarray(x).save(path, compress_level=1)
        labels = [dict(id=idx * 10 + k, image_id=idx, category_id=p["class_id"],
                       component=k, bbox=box, area=box[2] * box[3], iscrowd=0)
                  for k, (p, box) in enumerate(zip(params, boxes))]
        row = dict(id=idx, scene_id=scene, file_name=path.name, sha256=file_hash(path),
                   noise=family, snr_db=snr, noise_seed=seed, overlap=overlap,
                   width=tf.size, height=tf.size, labels=labels)
        if split == "train":
            # 先在 IQ 上删除信号，再做同样的 AGC 和 STFT。两目标共用完全相同的噪声。
            twin = mix = np.zeros_like(x, dtype=np.float32)
            if family != "white":
                twin = gray(y).astype(np.float32) - gray(z)
                mix = x.astype(np.float32) - gray(z + signal)
            a, c = axes(twin)
            u, v = axes(mix)
            target = path.with_suffix(".npz")
            np.savez(target, twin=a, mix=u, offsets=[c, v])
            row["teacher"] = file_hash(target)
        rows.append(row)
    fingerprint = digest([{k: v for k, v in p.items() if not k.endswith("seed")}
                          for p in params]) if params else None
    return rows, fingerprint


def version():
    files = [Path(__file__), CONFIG, *sorted((REPOSITORY / "dataser_process/lpi_sim").glob("*.py"))]
    return digest([file_hash(p) for p in files] + [np.__version__, scipy.__version__, Image.__version__])


def build(stage, workers, base=CACHE):
    dest = base / stage
    dest.mkdir(parents=True, exist_ok=False)
    seen, hashes, summary = set(), set(), {}
    code = version()
    with ProcessPoolExecutor(workers) as pool:
        for split in SIZES[stage]:
            folder = dest / split
            folder.mkdir()
            rows = []
            make = partial(generate, folder=folder, split=split)
            for group, fp in pool.map(make, jobs(stage, split)):
                if fp:
                    if fp in seen:
                        raise ValueError("重复场景")
                    seen.add(fp)
                for row in group:
                    if row["sha256"] in hashes:
                        raise ValueError("重复图片")
                    hashes.add(row["sha256"])
                rows.extend(group)
            write_json(folder / "index.json", rows)
            summary[split] = dict(images=len(rows), objects=sum(len(r["labels"]) for r in rows),
                                  empty=sum(not r["labels"] for r in rows),
                                  index=file_hash(folder / "index.json"))
            print(split, summary[split], flush=True)
    write_json(dest / "manifest.json", dict(stage=stage, version=code, seed=SEED, splits=summary))


def load(folder):
    manifest = read_json(folder.parent / "manifest.json")
    index = folder / "index.json"
    if manifest["version"] != version() or file_hash(index) != manifest["splits"][folder.name]["index"]:
        raise ValueError("生成器或数据索引已改变")
    rows = read_json(index)
    for row in rows:
        path = folder / row["file_name"]
        if file_hash(path) != row["sha256"] or (
            "teacher" in row and file_hash(path.with_suffix(".npz")) != row["teacher"]
        ):
            raise ValueError(path)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=SIZES)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.stage, args.workers)
