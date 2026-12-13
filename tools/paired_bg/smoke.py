"""在短程及中程子集上走通完整训练与汇总入口。所有临时编号仅属于本次测试目录。"""
import argparse
import gc
import re
from unittest.mock import patch

import torch

from . import full
from .data import CACHE, load, read_json, write_json
from .run import RUNS


class PlannedStop(Exception):
    """第一次保存后模拟中断。"""


def subsets(cfg):
    selections = {}
    for key in ("train", "select", "calibrate", "blind"):
        path = CACHE / cfg[key]
        rows = load(path)
        if key == "train":
            chosen = rows[:21] + rows[-3:]
        elif key == "blind":
            chosen = rows[:28]
            for family in ("white", "color", "burst", "mixed"):
                chosen += [r for r in rows if not r["labels"] and r["noise"] == family][:3]
        else:
            chosen = rows[:22] + rows[-10:]
        selections[path] = chosen
    return selections


def run(study):
    if not re.fullmatch(r"pipeline-test-\d{3}", study):
        raise ValueError("使用新的 pipeline-test-三位编号")
    env = full.check_environment()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = dict(full.CFG, train="short/train", select="medium/cal", calibrate="short/cal",
               blind="medium/confirm", monitor_epochs=[2], epochs=2, period=1, steps_per_epoch=1,
               warmup_steps=1, milestones=[1])
    selected = subsets(cfg)
    folder = RUNS / f"{study}__pipeline"
    folder.mkdir(parents=True)
    spec = folder / "smoke.json"
    write_json(spec, cfg)
    meta = dict(study=study, environment=env, config=cfg,
                images={str(p.relative_to(CACHE)): [r["id"] for r in rows] for p, rows in selected.items()})
    write_json(folder / "start.json", meta)
    save = full.save_state

    def stop(*args):
        save(*args)
        raise PlannedStop

    ids = []
    # 只替换预算、数据切片和输出位置。训练、权重读写、预测、校准及汇总执行原实现。
    with patch.multiple(full, SPEC=spec, CFG=cfg, RUNS=folder, load=selected.__getitem__):
        for seed in cfg["seed_pairs"]:
            for arm in ("raw", "frequency"):
                name = f"pb-{len(ids)+1:03d}"
                ids.append(name)
                if len(ids) == 1:
                    try:
                        with patch.object(full, "save_state", stop):
                            full.train(name, arm, seed, False)
                    except PlannedStop:
                        print("已模拟中断，加载第一轮保存的状态", flush=True)
                    gc.collect()
                    full.train(name, arm, seed, True)
                else:
                    full.train(name, arm, seed, False)
                gc.collect()
        full.test(ids)
    summaries = [read_json(p) for p in sorted(folder.glob("pb-*/finished.json"))]
    comparison, = folder.glob("test-*/evaluations/*/comparison.json")
    starts = sorted(read_json(p)["first"] for p in folder.glob("pb-001__*/segments/*/start.json"))
    assert starts == [0, 1] and len(summaries) == 6
    assert len(read_json(comparison)["delta_per_seed"]) == 3
    assert len(read_json(comparison.with_name("trajectory.json"))["2"]["delta_per_seed"]) == 3
    write_json(folder / "verification.json", dict(**meta, completed=len(summaries), resume_from=starts,
               comparison=str(comparison.relative_to(folder)), peak_bytes=torch.cuda.max_memory_allocated(),
               scope="仅用于检查执行流程，所有图来自 short 和 medium，未运行完整规模测试。"))
    print("两轮训练、断点恢复、六组校准与配对汇总均完成", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    run(parser.parse_args().study)
