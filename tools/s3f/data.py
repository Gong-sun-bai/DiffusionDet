"""Generate matched synthetic observations without touching LPI_COCO or its test set."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import lfilter

from dataser_process.lpi_sim import CLASSES
from dataser_process.lpi_sim.common import (
    digest,
    file_hash,
    load_config,
    read_json,
    seed_for,
    write_json,
)
from dataser_process.lpi_sim.signals import parameters, waveform
from dataser_process.lpi_sim.time_frequency import (
    Spectrogram,
    energy_bbox,
    box_overlap,
    support_mask,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "dataser_process/configs/lpi5_v1.yaml"
SEED = 20261213
# (number of independent signal scenes, background windows per noise family)
SIZES = {
    "cpu": {"train": (50, 40), "cal": (20, 32), "tune": (30, 24)},
    "pilot": {
        "train": (240, 192),
        "cal": (40, 128),
        "tune": (60, 48),
        "confirm": (80, 96),
    },
    "full": {"train": (3300, 6600), "cal": (300, 990), "test": (1000, 1650)},
}
STRESS = (
    ("awgn", 6),
    ("awgn", -10),
    ("awgn", -14),
    ("ar", -10),
    ("impulse", -10),
    ("ar", -14),
)


def spec(profile, split):
    if split not in SIZES[profile]:
        raise ValueError("Invalid split")
    if split in ("train", "cal"):
        levels = range(-10, 10, 2) if profile == "full" else (-10, -6, 0, 6)
        return [("awgn", s) for s in levels]
    return list(STRESS)


def jobs(profile, split):
    n, b = SIZES[profile][split]
    views = spec(profile, split)
    families = sorted(set(f for f, _ in views))
    for i in range(n + b * len(families)):
        scene = f"s3f-{profile}-{split}-{i:06d}"
        count = 1 + (i // 5) % 5 if i < n else 0
        # Each block of five has the same count, rotated classes and varied waveform parameters.
        if count:
            rng = np.random.default_rng(seed_for(SEED, profile, split, i // 5))
            classes = [int((j + i) % 5) for j in rng.permutation(5)[:count]]
        else:
            classes = []
        yield dict(
            scene_id=scene,
            classes=classes,
            variants=[i // 5 + j for j in range(count)],
            overlap=count > 1 and i % 2 == 0,
            views=views if count else [(families[(i - n) // b], None)],
            offset=1 + i * len(views),
        )


def observation(cfg, params, waves, seed, family, snr, hard):
    n = round(cfg["signal"]["fs_hz"] * cfg["signal"]["duration_s"])
    rng = np.random.default_rng(seed)
    noise = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    if family == "ar":
        noise = lfilter([1.0], [1.0, -(0.85 if hard else 0.65)], noise)
    elif family == "impulse":
        noise *= np.where(rng.random(n) < 0.004, 20 if hard else 12, 1)
    elif family != "awgn":
        raise ValueError(family)
    noise /= np.sqrt(np.mean(abs(noise) ** 2))
    received = noise.copy()
    for p, w in zip(params, waves):
        region = slice(p["start"], p["start"] + p["length"])
        power = np.mean(abs(noise[region]) ** 2) / np.mean(abs(w[region]) ** 2)
        received += w * np.sqrt(power * 10 ** (snr / 10))
    return received


def make_scene(args):
    folder, profile, split, job = args
    cfg = load_config(CONFIG)
    cfg["seed"] = SEED
    tf = Spectrogram(cfg)
    size = 160 if profile == "cpu" else tf.size
    scene = job["scene_id"]
    for attempt in range(cfg["annotation"]["max_attempts"]):
        params = parameters(cfg, job, attempt)
        if job["overlap"]:
            a, b = sorted(params[:2], key=lambda p: -p["length"])
            b["start"], b["fc_hz"] = a["start"], a["fc_hz"]
        waves = [waveform(p, cfg) for p in params]
        powers = [tf.power(w) for w in waves]
        boxes = [energy_bbox(p, cfg) for p in powers]
        overlap = max(
            (box_overlap(a, b) for a, b in combinations(boxes, 2)), default=0.0
        )
        if not job["overlap"] or overlap >= cfg["annotation"]["overlap_min"]:
            break
    else:
        raise ValueError(f"Overlap unmet: {scene}")
    masks = []
    if split == "train" and boxes:
        for p in powers:
            m = support_mask(p, cfg["annotation"]["support_energy"])
            s = size // 4
            masks.append(m.reshape(s, tf.size // s, s, tf.size // s).max(axis=(1, 3)))
        mask_path = folder / (scene + ".npy")
        np.save(mask_path, np.stack(masks), allow_pickle=False)
    rows = []
    for j, (family, snr) in enumerate(job["views"]):
        seed = seed_for(SEED, scene, family, snr)
        iq = observation(
            cfg, params, waves, seed, family, snr, split in ("confirm", "test")
        )
        rgb, _ = tf.render(tf.power(iq, agc=True))
        image = Image.fromarray(rgb[:, :, 0])
        if size != tf.size:
            image = image.resize((size, size), Image.Resampling.BOX)
        idx = job["offset"] + j
        path = folder / f"{idx:07d}.png"
        image.save(path, compress_level=1)
        labels = []
        for k, (p, box) in enumerate(zip(params, boxes)):
            x, y, w, h = [v * size / tf.size for v in box]
            labels.append(
                dict(
                    id=idx * 10 + k,
                    image_id=idx,
                    component=k,
                    category_id=p["class_id"],
                    bbox=[x, y, w, h],
                    area=w * h,
                    iscrowd=0,
                )
            )
        rows.append(
            dict(
                id=idx,
                scene_id=scene,
                file_name=path.name,
                sha256=file_hash(path),
                width=size,
                height=size,
                noise=family,
                snr_db=snr,
                noise_seed=seed,
                overlap=overlap,
                labels=labels,
            )
        )
    return (
        rows,
        digest(params) if params else None,
        file_hash(mask_path) if masks else None,
    )


def generator_hash():
    files = [
        Path(__file__),
        CONFIG,
        *sorted((ROOT / "dataser_process/lpi_sim").glob("*.py")),
    ]
    return digest([file_hash(p) for p in files])


def build(base, profile, workers):
    base.mkdir(parents=True, exist_ok=False)
    seen = set()
    scenes = set()
    summary = {}
    for split in SIZES[profile]:
        folder = base / split
        folder.mkdir()
        rows = []
        masks = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for group, fingerprint, mask in pool.map(
                make_scene, ((folder, profile, split, j) for j in jobs(profile, split))
            ):
                key = group[0]["scene_id"]
                if key in scenes or (fingerprint is not None and fingerprint in seen):
                    raise ValueError(f"Repeated scene: {key}")
                scenes.add(key)
                if fingerprint:
                    seen.add(fingerprint)
                if mask:
                    masks[key + ".npy"] = mask
                rows.extend(group)
        write_json(folder / "index.json", dict(rows=rows, masks=masks))
        summary[split] = dict(
            windows=len(rows),
            background=sum(not r["labels"] for r in rows),
            overlap_windows=sum(r["overlap"] >= 0.2 for r in rows),
            objects=sum(len(r["labels"]) for r in rows),
            by_class={
                name: sum(a["category_id"] == k for r in rows for a in r["labels"])
                for k, name in enumerate(CLASSES, 1)
            },
            index=file_hash(folder / "index.json"),
        )
        print(split, summary[split], flush=True)
    write_json(
        base / "manifest.json",
        dict(profile=profile, seed=SEED, generator=generator_hash(), splits=summary),
    )


def load_split(base, profile, split, verify=True):
    manifest = read_json(base / "manifest.json")
    folder = base / split
    index = folder / "index.json"
    if (
        manifest["profile"] != profile
        or manifest["generator"] != generator_hash()
        or manifest["splits"][split]["index"] != file_hash(index)
    ):
        raise ValueError("Incompatible dataset or modified generator/index")
    data = read_json(index)
    if verify:
        for file, expected in [
            (r["file_name"], r["sha256"]) for r in data["rows"]
        ] + list(data["masks"].items()):
            if file_hash(folder / file) != expected:
                raise ValueError(f"Corrupt data: {file}")
    return data["rows"]
