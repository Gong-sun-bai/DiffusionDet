#!/usr/bin/env python3
"""从现有 LPI 配置创建新正式实验；只准备配置，不启动训练。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import re
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.lpi_common import ROOT, discover_configs
from tools.validate_experiment_configs import resolved_config
from experiment_manager import metadata_from_cfg, validate_metadata, validate_training_parameters


def create_experiment(template, new_id, seed=None, root=ROOT):
    root = Path(root).resolve()
    yolo = template.startswith("yolo-")
    pattern = r"yolo-lpi-\d{3}" if yolo else r"lpi-\d{3}"
    if not re.fullmatch(pattern, new_id):
        raise ValueError(f"新 ID 必须匹配 {pattern}")
    if seed is not None and seed < 0:
        raise ValueError("seed 必须非负")
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    with (cache / "lpi_config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        configs = discover_configs(root)
        if template not in configs:
            raise ValueError(f"模板不存在：{template}")
        occupied = new_id in configs or any(root.glob(f"runs/*/{new_id}__*")) or any(
            root.glob(f"runs/yolo/*/{new_id}__*")
        )
        index = root / "summary.json"
        if index.is_file():
            occupied |= any(e["exp_id"] == new_id for e in json.loads(index.read_text())["experiments"])
        if occupied:
            raise ValueError(f"实验 ID 已占用：{new_id}")
        cfg = deepcopy(resolved_config(configs[template]))
        actual_seed = seed if seed is not None else cfg.get("seed" if yolo else "SEED", 40244023)
        if yolo:
            cfg["name"] = new_id + "__" + cfg["name"].split("__", 1)[1]
            cfg["name"] = re.sub(r"seed\d+", f"seed{actual_seed}", cfg["name"])
            cfg["seed"] = actual_seed
        else:
            meta = cfg["EXPERIMENT"]
            meta["ID"] = new_id
            meta["NAME"] = re.sub(r"seed\d+", f"seed{actual_seed}", meta["NAME"])
            meta["DESCRIPTION"] = f"以 {template} 为模板的新独立复现实验；seed={actual_seed}，其余配方保持模板设置。"
            cfg["SEED"] = actual_seed
            validate_metadata(metadata_from_cfg(cfg))
            solver = cfg["SOLVER"]
            steps = solver["STEPS"]
            if isinstance(steps, str):
                import ast

                steps = ast.literal_eval(steps)
            validate_training_parameters(seed=actual_seed, max_iter=solver["MAX_ITER"], steps=steps)
        target = root / ("configs/yolo/lpi" if yolo else "configs/experiments/lpi") / (new_id + ".yaml")
        with target.open("x", encoding="utf-8") as handle:
            handle.write(f"# 从 {template} 创建；独立实验，未启动训练。\n")
            yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="template", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    path = create_experiment(args.template, args.id, args.seed)
    print(f"配置已创建：{path.relative_to(ROOT)}；训练须另行显式启动。")
    from tools.summarize_experiments import safe_refresh

    safe_refresh(ROOT)


if __name__ == "__main__":
    main()
