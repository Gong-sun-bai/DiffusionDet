"""Archive CPU diagnostics with their paired scene numerators. No weight or image exports."""

import argparse
import csv
import io
import json
from pathlib import Path

from dataser_process.lpi_sim.common import atomic_bytes

from .data import ROOT, file_hash, read_json, write_json
from .decision import CENTERED, interaction, paired_interval, read_run, run_dir
from .train import ARMS, SEEDS


def export(root, dest):
    seed = SEEDS[0]
    report = {
        "profile": "cpu",
        "training_seed": seed,
        "training_arms": list(ARMS),
        "additional_tune_only": list(CENTERED),
        "units": "fractions, milliseconds, counts",
        "eligibility": "diagnostic only",
        "runs": {},
        "scene_TP_N": {},
        "training_trace": {},
    }
    runs = report["runs"]
    pools = report["scene_TP_N"]
    for arm in [*ARMS, *CENTERED]:
        result, scenes = read_run(root, arm, seed, "tune", "cpu")
        folder = run_dir(root, CENTERED.get(arm, arm), seed)
        if result["weights"] != file_hash(folder / "final.pth"):
            raise ValueError("Modified checkpoint")
        if result["data"] != file_hash(ROOT / ".cache/s3f/cpu/manifest.json"):
            raise ValueError("Data fingerprint mismatch")
        if arm in ARMS:
            trace = [
                json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()
            ]
            assert trace[-1]["step"] == result["steps"]
            report["training_trace"][arm] = trace
        else:
            for key in ("weights", "thresholds"):
                assert runs[CENTERED[arm]][key] == result[key]
        runs[arm] = result
        pools[arm] = scenes
    for key in ("initial", "stream", "data", "batch", "steps"):
        if len({r[key] for r in runs.values()}) != 1:
            raise ValueError(f"Mismatched {key}")
    report["interaction"] = interaction(pools)
    report["oracle_roi_retrieval"] = read_json(root / "oracle-retrieval.json")
    report["center_vs_source"] = read_json(root / "centering.json")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "arm",
            "AP_pct",
            "AP50_pct",
            "AP75_pct",
            "shift_Pd_pct",
            "delta_vs_flow_pp",
            "ci_low_pp",
            "ci_high_pp",
            "F1_pct",
            "FP_obj",
            "FP_win",
            "N_background",
            "AR_FP_win",
            "low_fa_Pd_pct",
            "low_fa_precision_pct",
            "low_fa_FP_obj",
            "low_fa_FP_win",
        ]
    )
    for arm, r in runs.items():
        a, b = r["f1"], r["low_fa"]
        pd = a["shift"]["Pd"]
        low, high = paired_interval([(pools["flow"], pools[arm])])
        metrics = [
            *map(r["coco"]["all"].get, ("AP", "AP50", "AP75")),
            pd,
            pd - runs["flow"]["f1"]["shift"]["Pd"],
            low,
            high,
            a["F1"],
        ]
        writer.writerow(
            [
                arm,
                *[round(100 * x, 5) for x in metrics],
                a["FP_obj"],
                a["FP_win"],
                a["N_noise"],
                a["background"]["ar"]["FP_win"],
                round(100 * b["Pd"], 5),
                round(100 * b["precision"], 5),
                b["FP_obj"],
                b["FP_win"],
            ]
        )
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "results.json", report)
    atomic_bytes(dest / "metrics.csv", buffer.getvalue().encode())
    print(report["interaction"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study_root", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    export(args.study_root, args.destination)
