"""Pre-specified selection. Relative to the t=0-mixed Flow arm, never the weaker control."""

import numpy as np

from .data import file_hash, read_json, write_json

CONTROL = {"flow", "ddim", "shuffle"}
CENTERED = {"flow_center": "flow", "rank_center": "rank"}


def training_arms(arms):
    """Collapse evaluation-only variants onto their frozen source checkpoints."""
    return list(dict.fromkeys(CENTERED.get(a, a) for a in arms))


def interaction(pools, reps=2000):
    # Paired difference-in-differences. The same scene indices apply to the four cells.
    names = ("rank_center", "rank", "flow_center", "flow")
    ids = sorted(pools["flow"])
    data = np.array([[pools[name][k] for k in ids] for name in names])
    if not np.all(data[:, :, 1] == data[0, :, 1]):
        raise ValueError("Inconsistent scene counts")
    hits = np.array([1, -1, -1, 1]) @ data[:, :, 0]
    counts = data[0, :, 1]
    index = np.random.default_rng(1312).integers(len(ids), size=(reps, len(ids)))
    values = hits[index].sum(1) / counts[index].sum(1)
    return {
        "estimate": float(hits.sum() / counts.sum()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def evaluated_arms(arms):
    """Keep the prespecified interaction contrast, without expanding the shortlist."""
    if "rank" in arms or "rank_center" in arms:
        return list(dict.fromkeys([*arms, "flow_center", "rank", "rank_center"]))
    return list(arms)


def run_dir(root, arm, seed):
    return root / f"{arm}-{seed}"


def read_run(root, arm, seed, split, profile):
    folder = run_dir(root, arm, seed)
    result = read_json(folder / (split + ".json"))
    proof = read_json(folder / "trained.json")
    if (result["arm"], result["seed"], result["split"], result["profile"]) != (
        arm,
        seed,
        split,
        profile,
    ):
        raise ValueError("Wrong run identity")
    if any(result[k] != v for k, v in proof.items()):
        raise ValueError("Report/weights mismatch")
    if result["thresholds"] != read_json(folder / "thresholds.json")["thresholds"]:
        raise ValueError("Working point changed")
    scenes = read_json(folder / (split + "-scenes.json"))
    if (
        not scenes
        or sum(n for _, n in scenes.values()) != result["f1"]["shift"]["N_obj"]
        or (sum(t for t, _ in scenes.values()) != result["f1"]["shift"]["TP_obj"])
    ):
        raise ValueError("Missing or inconsistent OOD evidence")
    return result, scenes


def paired_interval(pairs, reps=2000):
    """Resample scenes jointly across treatments and seeds. Seeds are fixed, not iid windows."""
    x = []
    ids = sorted(pairs[0][0])
    for ref, trial in pairs:
        if sorted(ref) != ids or sorted(trial) != ids:
            raise ValueError("Different scene pools")
        if any(ref[k][1] != trial[k][1] or ref[k][1] <= 0 for k in ids):
            raise ValueError("GT counts differ")
        x.append([[trial[k][0] - ref[k][0], ref[k][1]] for k in ids])
    rng = np.random.default_rng(1312)
    pooled = np.array(x).sum(0)
    samples = pooled[rng.integers(len(ids), size=(reps, len(ids)))].sum(1)
    return np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]).tolist()


def differences(ref, trial):
    for key in (
        "initial",
        "stream",
        "data",
        "steps",
        "batch",
        "torch",
        "device",
        "seed",
    ):
        if ref[key] != trial[key]:
            raise ValueError(f"Unmatched comparison: {key}")
    a, b = ref["f1"], trial["f1"]
    low, high = ref["low_fa"], trial["low_fa"]
    return {
        "shift": b["shift"]["Pd"] - a["shift"]["Pd"],
        "ap": trial["coco"]["all"]["AP"] - ref["coco"]["all"]["AP"],
        "ap75": trial["coco"]["all"]["AP75"] - ref["coco"]["all"]["AP75"],
        "id_pd": b["groups"]["awgn_-10"]["Pd"] - a["groups"]["awgn_-10"]["Pd"],
        "precision": high["precision"] - low["precision"],
        "low_fp": high["FP_obj"] - low["FP_obj"],
        "low_fp_allowance": 0.05 * low["FP_obj"],
        "extra_windows": max(b["FP_win"] - a["FP_win"], high["FP_win"] - low["FP_win"]),
        "latency_ratio": trial["p95_ms"] / ref["p95_ms"],
    }


def gate(rows, ci, confirm):
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    checks = {
        "shift_Pd": mean["shift"] >= 0.01,
        "AP": mean["ap"] >= -0.005,
        "AP75": mean["ap75"] >= -0.01,
        "ID_Pd": mean["id_pd"] >= -0.02,
        "low_fa_precision": mean["precision"] >= -0.02,
        "low_fa_FP_obj": mean["low_fp"] <= mean["low_fp_allowance"],
        "FP_win": max(r["extra_windows"] for r in rows) <= 1,
        "P95": mean["latency_ratio"] <= 1.10,
        "seed_agreement": sum(r["shift"] > 0 for r in rows) > len(rows) / 2,
    }
    if confirm:
        checks["positive_interval"] = ci[0] > 0
    return mean, [k for k, v in checks.items() if not v]


def decide(root, profile, arms, seeds, stage):
    split = {
        "screen": "tune",
        "replicate": "tune",
        "confirm": "confirm",
        "test": "test",
    }[stage]
    if stage in ("replicate", "confirm", "test") and len(set(seeds)) != 3:
        raise ValueError("Three independent training seeds required")
    if "flow" not in arms or not arms:
        raise ValueError("Missing control")
    refs = [read_run(root, "flow", s, split, profile) for s in seeds]
    comparisons = {}
    eligible = []
    files = {}
    expanded = evaluated_arms(arms) if profile != "cpu" else arms
    pool = {}
    for arm in expanded:
        trials = [read_run(root, arm, s, split, profile) for s in seeds]
        if arm in ("flow", "flow_center", "rank", "rank_center"):
            pool[arm] = {
                k: np.sum([t[1][k] for t in trials], axis=0).tolist()
                for k in trials[0][1]
            }
        for s in seeds:
            folder = run_dir(root, arm, s)
            for f in (
                "thresholds.json",
                split + ".json",
                split + "-scenes.json",
                "trained.json",
            ):
                files[str((folder / f).relative_to(root))] = file_hash(folder / f)
        if arm == "flow":
            continue
        rows = [differences(a[0], b[0]) for a, b in zip(refs, trials)]
        ci = paired_interval([(a[1], b[1]) for a, b in zip(refs, trials)])
        mean, failed = gate(rows, ci, stage in ("confirm", "test"))
        if profile != "cpu" and any(
            entry["Pfa"] > 0.10
            for result, _ in trials
            for entry in result["f1"]["background"].values()
        ):
            failed.append("background_family")
        comparisons[arm] = {
            "mean": mean,
            "per_seed": rows,
            "shift_ci95": ci,
            "failed": failed,
        }
        if not failed and arm in arms and arm not in CONTROL and profile == "pilot":
            eligible.append(arm)
    eligible.sort(key=lambda k: (-comparisons[k]["mean"]["shift"], k))
    selected = eligible[: 2 if stage == "screen" else 1]
    record = {
        "profile": profile,
        "stage": stage,
        "split": split,
        "arms": list(arms),
        "seeds": list(seeds),
        "selected": selected,
        "comparisons": comparisons,
        "evidence": files,
    }
    if len(pool) == 4:
        record["interaction"] = interaction(pool)
    write_json(root / (stage + ".json"), record)
    return record


def previous(root, stage):
    d = read_json(root / (stage + ".json"))
    if d["stage"] != stage or d["profile"] != "pilot":
        raise ValueError("Only standard pilot evidence can advance")
    for name, expected in d["evidence"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Evidence changed: {name}")
    # Recompute from frozen reports. Immutable write_json rejects edited selections.
    decide(root, "pilot", d["arms"], d["seeds"], stage)
    if not d["selected"]:
        raise ValueError(f"No method passed {stage}. Do not open the next split.")
    return ["flow", *d["selected"]]
