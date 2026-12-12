"""Run from the repository root with python -m tools.s3f."""

import argparse
import fcntl
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .data import ROOT, SIZES, build, file_hash, read_json, write_json
from .decision import CENTERED, decide, evaluated_arms, previous, run_dir, training_arms


def sources():
    files = []
    for folder in (
        "tools/s3f",
        "diffusiondet",
        "detectron2",
        "dataser_process/lpi_sim",
        "configs",
    ):
        files.extend(
            p for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".yaml")
        )
    files.extend(
        ROOT / p
        for p in (
            "train_net.py",
            "tools/lpi_metrics.py",
            "tools/lpi_common.py",
            "dataser_process/configs/lpi5_v1.yaml",
        )
    )
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(files)}


def bind(root, base, resume):
    """Refuse to pool results across edits or silently resume an occupied study."""
    record = {"files": sources(), "manifest": file_hash(base / "manifest.json")}
    path = root / "identity.json"
    if not path.exists():
        if resume or any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Missing study metadata. Use a new study ID.")
        for rel in record["files"]:
            dst = root / "snapshot" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dst)
        write_json(path, record)
    elif read_json(path) != record:
        raise ValueError("Source or data changed. Use a new study ID.")


def require_devices(profile, gpus, workers):
    if profile == "cpu":
        return ["cpu"] * workers
    import torch

    ids = gpus.split(",")
    if (
        not ids
        or any(not i.isdecimal() for i in ids)
        or len(set(map(int, ids))) != len(ids)
    ):
        raise ValueError("Each visible GPU may be assigned once")
    devices = [torch.cuda.get_device_properties(int(i)) for i in ids]
    if len({d.name for d in devices}) != 1:
        raise ValueError("Use the same GPU model for comparable measurements")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    return [visible.split(",")[int(i)] for i in ids] if visible else ids


def dispatch(root, profile, tasks, slots, resume, arms):
    def worker(slot, queue):
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        env["CUDA_VISIBLE_DEVICES"] = "" if slot == "cpu" else slot
        for arm, seed, action in queue:
            job = [
                sys.executable,
                "-m",
                "tools.s3f.worker",
                str(root),
                profile,
                arm,
                str(seed),
                action,
            ]
            if arm + "_center" in arms:
                job.append("--center")
            if resume:
                job.append("--resume")
            print(f"[{slot}] {action} {arm} {seed}", flush=True)
            with (root / f"{arm}-{seed}.log").open("a") as log:
                subprocess.run(
                    job,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures = [
            pool.submit(worker, slot, tasks[i :: len(slots)])
            for i, slot in enumerate(slots)
        ]
        for future in futures:
            future.result()


def execute(a, root, base):
    from .train import ARMS, SEEDS

    stage = a.action
    if stage == "screen":
        arms = list(ARMS) + (list(CENTERED) if a.profile == "pilot" else [])
        seeds = SEEDS[:1]
        tasks = [(arm, seeds[0], "tune") for arm in training_arms(arms)]
    elif stage in ("replicate", "confirm"):
        kind = "screen" if stage == "replicate" else "replicate"
        arms = previous(root, kind)
        seeds = SEEDS
        task_seeds = seeds[1:] if stage == "replicate" else seeds
        tasks = [
            (arm, s, "tune" if stage == "replicate" else "confirm")
            for s in task_seeds
            for arm in training_arms(arms)
        ]
    else:
        pilot = root.parent / "pilot"
        if read_json(pilot / "identity.json")["files"] != sources():
            raise ValueError("Full training must use the confirmed implementation")
        arms = previous(pilot, "confirm")
        seeds = SEEDS
        if stage == "full":
            if a.arm not in training_arms(arms) or a.seed not in seeds:
                raise ValueError(
                    f"Choose one of {training_arms(arms)} and a seed from {seeds}"
                )
            tasks = [(a.arm, a.seed, "train")]
        else:
            tasks = [(arm, s, "test") for s in seeds for arm in training_arms(arms)]
            for arm, s, _ in tasks:
                if not (run_dir(root, arm, s) / "trained.json").exists():
                    raise ValueError("Complete all full runs before reading test")
    decision = root / (stage + ".json")
    if decision.exists():
        raise ValueError("Stage already finished. Read " + str(decision))
    if stage != "screen" and stage != "full" and not (root / "identity.json").exists():
        raise ValueError("Missing previous stage")
    slots = require_devices(a.profile, a.gpus, a.workers)
    if stage == "full" and len(slots) != 1:
        raise ValueError("Select one GPU per full run")
    bind(root, base, a.resume)
    controls = evaluated_arms(arms) if a.profile != "cpu" else arms
    dispatch(root, a.profile, tasks, slots, a.resume, controls)
    if stage != "full":
        record = decide(root, a.profile, arms, seeds, stage)
        print(f"{decision}  selected={record['selected']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("prepare", "plan", "screen", "replicate", "confirm", "full", "test"),
    )
    parser.add_argument("--profile", choices=SIZES, default="pilot")
    parser.add_argument("--study", default="s3f01")
    parser.add_argument(
        "--gpus",
        default="0",
        help="Comma-separated visible GPU indices, one job per GPU",
    )
    parser.add_argument(
        "--workers", type=int, default=3, help="Data generation or CPU parallelism"
    )
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue interrupted stage with matching evidence",
    )
    a = parser.parse_args()
    if a.workers < 1 or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,55}", a.study):
        parser.error("A positive worker count and simple study ID are required")
    base = ROOT / ".cache/s3f" / a.profile
    if a.action == "prepare":
        build(base, a.profile, a.workers)
        return
    if a.action == "plan":
        from .train import ARMS, BUDGET, SEEDS

        print(
            "scenes/background per family",
            SIZES[a.profile],
            "budget",
            BUDGET[a.profile],
            "seeds",
            SEEDS,
        )
        for k, v in ARMS.items():
            print(k, v)
        if a.profile != "cpu":
            print("Evaluation-only controls", CENTERED)
        return
    if (a.profile == "cpu" and a.action != "screen") or (
        (a.action in ("full", "test")) != (a.profile == "full")
    ):
        parser.error(
            "Use cpu only for screen, pilot for screen/replicate/confirm, full for full/test"
        )
    root = ROOT / "runs/s3f" / a.study / a.profile
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(a, root, base)


if __name__ == "__main__":
    main()
