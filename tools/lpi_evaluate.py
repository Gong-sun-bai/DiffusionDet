"""One command: validation inference -> frozen thresholds -> test inference -> SNR report."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.lpi_common import (
    ROOT,
    DATA,
    CONFIGS,
    experiment,
    timestamp,
    run_python,
    prediction_identity,
    load_predictions,
    write_json,
    read_json,
    evaluation_run,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment_id", choices=CONFIGS)
    p.add_argument(
        "--reuse", type=Path, help="已有完整评价目录；核验指纹后复用 val/test 预测，重新生成报告"
    )
    p.add_argument("--snr-bin-edges", type=float, nargs="+")
    p.add_argument("--external-noise", type=Path)
    p.add_argument("--run-dir", type=Path, help="显式读取迁移后的历史运行，核对身份与冻结配置")
    a = p.parse_args()
    config, cfg, run, weights = (
        evaluation_run(a.experiment_id, a.run_dir) if a.run_dir else experiment(a.experiment_id)
    )
    if not weights.is_file():
        raise ValueError(f"最佳权重不存在：{weights}")
    import fcntl

    lock = ROOT / ".cache/lpi_gpu.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = run / "evaluations" / timestamp()
        output.mkdir(parents=True, exist_ok=False)
        bundles = {}
        env = "yolo" if a.experiment_id.startswith("yolo-") else "Difdet"
        # 顺序固定：val 预测 → val 阈值冻结 → test 预测 → 分 SNR 报告。
        # --reuse 仍核验当前配置/权重/实现的完整指纹，不能复用已漂移的预测。
        for split in ["val", "test"]:
            bundle = (a.reuse.resolve() if a.reuse else output) / split
            if a.reuse and (a.reuse / "evaluation.json").is_file():
                bundle = Path(read_json(a.reuse / "evaluation.json")["bundles"][split])
            if a.reuse:
                # Coverage and source validation runs without importing either training framework.
                load_predictions(
                    bundle, DATA, split, prediction_identity(config, weights, DATA, split)
                )
            else:
                run_python(
                    env,
                    "tools/lpi_predict.py",
                    "--config",
                    config,
                    "--weights",
                    weights,
                    "--data-root",
                    DATA,
                    "--split",
                    split,
                    "--output",
                    bundle,
                )
            bundles[split] = str(bundle)
            if split == "val":
                run_python(
                    "Difdet",
                    "tools/lpi_metrics.py",
                    "calibrate",
                    "--data-root",
                    DATA,
                    "--predictions",
                    bundle,
                    "--output",
                    output / "thresholds.json",
                )
        flags = []
        if a.snr_bin_edges:
            flags += ["--snr-bin-edges", *map(str, a.snr_bin_edges)]
        if a.external_noise:
            flags += ["--external-noise", str(a.external_noise.resolve())]
        run_python(
            "Difdet",
            "tools/lpi_metrics.py",
            "evaluate",
            "--data-root",
            DATA,
            "--predictions",
            bundles["test"],
            "--thresholds",
            output / "thresholds.json",
            "--output",
            output / "report",
            *flags,
        )
        write_json(
            output / "evaluation.json",
            {
                "status": "completed",
                "experiment_id": a.experiment_id,
                "bundles": bundles,
                "weights": str(weights),
            },
        )
        print(f"评价完成：{output}/report/report.md")
        from tools.summarize_experiments import safe_refresh

        safe_refresh(ROOT)


if __name__ == "__main__":
    main()
