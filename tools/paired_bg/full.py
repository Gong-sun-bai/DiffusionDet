"""完整训练的一臂及六个 best 的统一终测。默认只预检。"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import random
import re
import shutil

import numpy as np
import torch

from tools.lpi_common import git_state, NAMES
from tools.lpi_metrics import build_statistics, coco_metrics, select_thresholds
from tools.lpi_predict import diffusion_config
from tools.lpi_train import check_environment
from .adapt import train_epoch
from .axis_report import paired_f1
from .data import CACHE, REPOSITORY, digest, file_hash, load, read_json, write_json
from .model import PROTOCOL, pixels
from .report import score
from .run import RUNS, predict, snapshot

SPEC = PROTOCOL.with_name("full-protocol.json")
CFG = read_json(SPEC)


def initialize(seed, device="cuda", pretrained=True):
    from detectron2.modeling import build_model
    from detectron2.utils.env import seed_all_rng
    seed_all_rng(seed)
    cfg = diffusion_config(REPOSITORY / CFG["architecture"], "")
    cfg.defrost()
    cfg.MODEL.DEVICE = device
    cfg.MODEL.TIMM.PRETRAINED = pretrained
    cfg.freeze()
    return build_model(cfg)


def ap_on(model, arm, rows, dest):
    gt = dict(images=[{"id": r["id"]} for r in rows],
              annotations=[a for r in rows for a in r["labels"]],
              categories=[dict(id=i, name=n) for i, n in enumerate(NAMES, 1)])
    pred, _ = predict(model.eval(), None, arm, rows, CACHE / CFG["select"], dest, None)
    return coco_metrics(gt, pred, [r["id"] for r in rows])["all"]


def monitor(model, arm, epoch, segment):
    folder = CACHE / CFG["monitor"]
    rows = load(folder)
    path = segment / f"monitor-{epoch}.jsonl"
    predict(model.eval(), None, arm, rows, folder, path, None)
    unused = {name: {"threshold": None} for name in ("f1", "low_fa")}
    result = score((path, rows, CFG["monitor_threshold"], unused), cluster_counts=True)
    write_json(path.with_suffix(".json"), dict(epoch=epoch, prediction=file_hash(path), metrics=result))
    point = result["primary"]
    return dict(f1=point["all"]["F1"], mixed_pd=point["groups"]["mixed_-14"]["Pd"],
                fp_windows=point["noise"]["FP_win"])


def check_data():
    train = load(CACHE / CFG["train"])
    val = load(CACHE / CFG["select"])
    if len(train) != CFG["batch"] * CFG["steps_per_epoch"]:
        raise ValueError("训练数据与固定预算不符")
    audit = read_json(CACHE / "audit.json")
    for name in ("medium", "full"):
        if file_hash(CACHE / name / "manifest.json") != audit["stages"][name]["manifest"]:
            raise ValueError("数据清单有变动")
    return train, val


def read_source(root):
    return {rel: file_hash(REPOSITORY / rel) for rel in read_json(root / "source.json")}


def save_state(root, model, opt, epoch, best, best_epoch):
    temp = root / "model_latest.tmp.pth"
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                    best=best, best_epoch=best_epoch, best_sha256=file_hash(root / "model_best.pth"),
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(), python=random.getstate(), numpy=np.random.get_state()), temp)
    temp.replace(root / "model_latest.pth")
    (root / "last_checkpoint").write_text("model_latest.pth\n")


def train(identity, arm, seed, resume):
    from detectron2.utils.events import EventStorage
    if not re.fullmatch(r"pb-\d{3}", identity):
        raise ValueError("需要独立的 pb-三位编号")
    root = RUNS / f"{identity}__{arm}-{seed}"
    rows, val = check_data()
    occupied = list(RUNS.glob(identity + "__*"))
    if (not resume and occupied) or (resume and (occupied != [root] or (root / "finished.json").exists())):
        raise ValueError("请核对编号与恢复状态")
    meta = dict(identity=identity, arm=arm, seed=seed, protocol=file_hash(SPEC),
                data=file_hash(CACHE / "audit.json"))
    model = initialize(seed, pretrained=not resume)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    first, best, best_epoch = 0, -1., 0
    if resume:
        if (meta != read_json(root / "run.json") or read_source(root) != read_json(root / "source.json")
                or (root / "last_checkpoint").read_text().strip() != "model_latest.pth"):
            raise ValueError("恢复所需的身份、配置、数据或源码不符")
        state = torch.load(root / "model_latest.pth", map_location="cpu", weights_only=False)
        if file_hash(root / "model_best.pth") != state["best_sha256"]:
            raise ValueError("best 与恢复点不匹配")
        first, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
    else:
        root.mkdir(parents=True, exist_ok=False)
        snapshot(root)
        write_json(root / "run.json", meta)
        init = root / "initial.pth"
        torch.save(model.state_dict(), init)
        write_json(root / "initial.json", {"sha256": file_hash(init)})
    when = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    segment = root / "segments" / when
    segment.mkdir(parents=True)
    write_json(segment / "start.json", dict(first=first, git=git_state(), source=read_source(root)))
    images = torch.empty((len(rows), 640, 640), dtype=torch.uint8)
    for i, r in enumerate(rows):
        images[i] = pixels(CACHE / CFG["train"] / r["file_name"])
    with EventStorage() as events, (segment / "epochs.jsonl").open("x") as log:
        for e in range(first+1, CFG["epochs"]+1):
            order = np.random.default_rng([seed, e]).permutation(len(rows)).reshape(-1, CFG["batch"])
            losses = train_epoch(model.train(), opt, images, rows, order, arm, CFG, (e-1)*len(order))
            events.step()
            record = dict(epoch=e, step=e*len(order), loss=float(np.mean(losses)), order=digest(order.tolist()))
            if e in CFG["monitor_epochs"]:
                record["monitor"] = monitor(model, arm, e, segment)
            if e % CFG["period"] == 0:
                metrics = ap_on(model, arm, val, segment / f"val-{e}.jsonl")
                record["val"] = metrics
                if metrics["AP"] > best:
                    best, best_epoch = metrics["AP"], e
                    torch.save(model.state_dict(), segment / f"best-{e}.pth")
                    shutil.copyfile(segment / f"best-{e}.pth", root / "model_best.pth")
                save_state(root, model, opt, e, best, best_epoch)
            print(json.dumps(record), file=log, flush=True)
            print(record, flush=True)
    torch.save(model.state_dict(), root / "model_final.pth")
    write_json(root / "finished.json", dict(best=best, best_epoch=best_epoch,
               final_epoch=CFG["epochs"], best_sha256=file_hash(root / "model_best.pth")))


def pooled_comparison(records, candidate):
    """同一场景跨种子先合计，区间只反映这三次训练下的场景不确定性。"""
    seeds = CFG["seed_pairs"]
    def pool(arm):
        groups = [records[arm, seed]["clusters"] for seed in seeds]
        return {group: {key: np.sum([g[group][key] for g in groups], axis=0).tolist()
                        for key in clusters} for group, clusters in groups[0].items()}
    differences = [records[candidate, s]["primary"]["all"]["F1"]
                   - records["raw", s]["primary"]["all"]["F1"] for s in seeds]
    return dict(seeds=seeds, delta_per_seed=differences,
                sd=float(np.std(differences, ddof=1)), mean=float(np.mean(differences)),
                pooled=paired_f1(pool("raw"), pool(candidate)))


def test(identities):
    roots = {}
    for identity in identities:
        if not re.fullmatch(r"pb-\d{3}", identity):
            raise ValueError("终测需要正式编号")
        folder, = RUNS.glob(identity+"__*")
        meta = read_json(folder / "run.json")
        done = read_json(folder / "finished.json")
        if (meta["identity"] != identity or done["final_epoch"] != CFG["epochs"]
                or read_source(folder) != read_json(folder / "source.json")
                or meta["data"] != file_hash(CACHE / "audit.json") or meta["protocol"] != file_hash(SPEC)
                or done["best_sha256"] != file_hash(folder / "model_best.pth")):
            raise ValueError("终测证据不符")
        roots[meta["arm"], meta["seed"]] = folder
    candidate, = {a for a, _ in roots if a != "raw"}
    if set(roots) != {(a,s) for a in ("raw", candidate) for s in CFG["seed_pairs"]}:
        raise ValueError("两臂三种子未齐")
    for seed in CFG["seed_pairs"]:
        if read_json(roots["raw", seed] / "initial.json") != read_json(roots[candidate, seed] / "initial.json"):
            raise ValueError("两组初始化不匹配")
    root = RUNS / ("test-" + digest(sorted(identities))[:12])
    root.mkdir()
    snapshot(root)
    write_json(root / "start.json", dict(identities=identities, git=git_state(),
               protocol=file_hash(SPEC), data=file_hash(CACHE / "audit.json")))
    out = root / "evaluations" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    trajectory = {}
    for e in CFG["monitor_epochs"]:
        checkpoints = {key: sorted(path.glob(f"segments/*/monitor-{e}.json"))[-1]
                       for key, path in roots.items()}
        trajectory[e] = pooled_comparison({k: read_json(p)["metrics"]
                                           for k, p in checkpoints.items()}, candidate)
    write_json(out / "trajectory.json", trajectory)
    model = initialize(0, pretrained=False).eval()
    points, records = {}, {}
    for key in ("calibrate", "blind"):
        folder = CACHE / CFG[key]
        rows = load(folder)
        for (arm, seed), root in sorted(roots.items()):
            model.load_state_dict(torch.load(root / "model_best.pth", map_location="cpu", weights_only=True))
            path = out / f"{arm}-{seed}-{key}.jsonl"
            pred, ms = predict(model, None, arm, rows, folder, path, None)
            name = f"{arm}-{seed}"
            if key == "calibrate":
                gt = {r["id"]: r["labels"] for r in rows}
                points[name] = select_thresholds(build_statistics(gt, gt, pred))[0]
            else:
                del pred
                metrics = score((path, rows, points[name]["f1"]["threshold"],
                                dict(points[name], f1=points[f"raw-{seed}"]["f1"])), cluster_counts=True)
                metrics["common_f1"] = metrics.pop("f1")
                records[arm,seed] = metrics
                write_json(out / (name + ".json"), dict(metrics=metrics, p95_ms=float(np.percentile(ms[30:],95)),
                           source=root.name, best=file_hash(root / "model_best.pth"), prediction=file_hash(path)))
        if key == "calibrate":
            write_json(out / "thresholds.json", points)
    write_json(out / "comparison.json", pooled_comparison(records, candidate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", metavar="ID")
    parser.add_argument("--arm", choices=["raw", "frequency", "analytic"])
    parser.add_argument("--seed", type=int, choices=CFG["seed_pairs"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test", nargs=6)
    args = parser.parse_args()
    if args.train and args.test or (args.resume and not args.train):
        parser.error("训练、续训与终测互斥")
    if args.train and (not args.arm or args.seed is None):
        parser.error("训练需要明确的 arm 和 seed")
    if not (args.train or args.test):
        train_rows, val_rows = check_data()
        model = initialize(CFG["seed_pairs"][0], device="cpu")
        print("预检", len(train_rows), len(val_rows), sum(p.numel() for p in model.parameters()))
    else:
        with (CACHE / "full.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check_environment()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if args.train:
                train(args.train, args.arm, args.seed, args.resume)
            else:
                test(args.test)
