"""Fixed calibration, scene-clustered measurements and evaluation-time label isolation."""

import time

import numpy as np
import torch
from tools.lpi_metrics import (
    build_statistics,
    coco_metrics,
    counts,
    false_alarm,
    select_thresholds,
)
from .data import (
    CLASSES,
    digest,
    file_hash,
    load_split,
    read_json,
    seed_for,
    write_json,
)
from .train import build_model, config, sample


def summarize(stats, ids, threshold):
    c = counts(stats, ids, threshold)
    c["precision"] = c["TP_obj"] / max(1, c["TP_obj"] + c["FP_obj"])
    c.update(false_alarm(stats, ids, threshold))
    return c


def metrics(rows, predictions, thresholds):
    gt = {r["id"]: r["labels"] for r in rows}
    stats = build_statistics(gt, gt, predictions)
    coco = dict(
        images=[dict(id=r["id"], width=r["width"], height=r["height"]) for r in rows],
        annotations=[a for group in gt.values() for a in group],
        categories=[dict(id=i, name=n) for i, n in enumerate(CLASSES, 1)],
    )
    by_group = {}
    scenes = {}
    for r in rows:
        if not r["labels"]:
            continue
        by_group.setdefault(f"{r['noise']}_{r['snr_db']}", []).append(r["id"])
        if r["noise"] != "awgn" or r["snr_db"] < -10:
            scenes.setdefault(r["scene_id"], []).append(r["id"])
    out = {"coco": coco_metrics(coco, predictions, list(gt))}
    for label, threshold in thresholds.items():
        operating = summarize(stats, list(gt), threshold)
        operating["groups"] = {
            group: counts(stats, ids, threshold) for group, ids in by_group.items()
        }
        operating["overlap"] = counts(
            stats, [r["id"] for r in rows if r["overlap"] >= 0.2], threshold
        )
        operating["background"] = {
            f: false_alarm(stats, [r["id"] for r in rows if r["noise"] == f], threshold)
            for f in sorted({r["noise"] for r in rows})
        }
        operating["shift"] = counts(
            stats, [i for ids in scenes.values() for i in ids], threshold
        )
        out[label] = operating
    # One resampling unit is a complete physical scene, including all shifted views.
    per_scene = {}
    for scene, ids in scenes.items():
        values = counts(stats, ids, thresholds["f1"])
        per_scene[scene] = [values["TP_obj"], values["N_obj"]]
    return out, per_scene


@torch.no_grad()
def predict(model, base, split, rows, seed, device, preprocess=None):
    times = []
    predictions = {}
    for r in rows:
        item = sample(base / split, r)
        # The same initial random boxes for every method and every view of this scene.
        torch.manual_seed(seed_for(seed, split, r["scene_id"], "boxes"))
        if device == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        if preprocess is not None:
            item["image"] = preprocess(item["image"])
        result = model([item])[0]["instances"]
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - tic) * 1000)
        obj = result.to("cpu")
        xywh = obj.pred_boxes.tensor.clone()
        xywh[:, 2:] -= xywh[:, :2]
        predictions[r["id"]] = [
            dict(category_id=int(k) + 1, bbox=b, score=s)
            for k, b, s in zip(
                obj.pred_classes.tolist(), xywh.tolist(), obj.scores.tolist()
            )
        ]
    return predictions, float(np.percentile(times[10:], 95))


def evaluate(base, out, profile, arm, seed, device, split):
    proof = read_json(out / "trained.json")
    cfg = config(profile, arm, seed, device, training=False)
    if (
        proof["weights"] != file_hash(out / "final.pth")
        or proof["data"] != file_hash(base / "manifest.json")
        or proof["config"] != digest(config(profile, arm, seed, device).dump())
    ):
        raise ValueError("Weight, dataset or config changed")
    model = build_model(cfg)
    model.load_state_dict(
        torch.load(out / "final.pth", map_location="cpu", weights_only=True),
        strict=True,
    )
    model.eval()
    threshold_path = out / "thresholds.json"
    if split != "confirm":
        rows = load_split(base, profile, "cal")
        pred, _ = predict(model, base, "cal", rows, seed, device)
        gt = {r["id"]: r["labels"] for r in rows}
        choice, _ = select_thresholds(build_statistics(gt, gt, pred))
        thresholds = {k: v["threshold"] for k, v in choice.items()}
        if None in thresholds.values():
            raise ValueError("No feasible calibration threshold")
        write_json(
            threshold_path,
            dict(
                split="cal",
                weights=proof["weights"],
                data=proof["data"],
                thresholds=thresholds,
            ),
        )
    frozen = read_json(threshold_path)
    if frozen["split"] != "cal" or any(
        frozen[k] != proof[k] for k in ("data", "weights")
    ):
        raise ValueError("Calibration mismatch")
    thresholds = frozen["thresholds"]
    rows = load_split(base, profile, split)
    pred, p95 = predict(model, base, split, rows, seed, device)
    summary, per_scene = metrics(rows, pred, thresholds)
    write_json(out / (split + "-scenes.json"), per_scene)
    result = dict(**proof, split=split, thresholds=thresholds, p95_ms=p95, **summary)
    write_json(out / (split + ".json"), result)
    print(
        arm,
        seed,
        split,
        "AP",
        result["coco"]["all"]["AP"],
        "shift Pd",
        result["f1"]["shift"]["Pd"],
        flush=True,
    )
