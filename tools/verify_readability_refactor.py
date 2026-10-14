#!/usr/bin/env python3
"""用同一固定输入比较两个源码目录；只在指定的临时输出目录写验证结果。

先对改前源码运行 --capture，再对新源码运行 --capture --compare 改前结果。
使用 Difdet Python、CPU 和相同依赖。测试缩小图像/proposal 数以控制耗时，
保留真实网络宽度、六级头、损失、反向传播和优化步骤；不代表正式 AP 评价。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def tensor_hash(value):
    import torch

    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
        return hashlib.sha256(
            str((array.shape, array.dtype)).encode() + array.tobytes()
        ).hexdigest()
    if isinstance(value, dict):
        return {key: tensor_hash(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [tensor_hash(item) for item in value]
    return value


def capture(source):
    # 必须在任何仓库导入前选择源码根目录；对照运行在独立进程中执行。
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    from detectron2.config import get_cfg
    from detectron2.layers import ShapeSpec
    from detectron2.modeling import build_model
    from detectron2.structures import Boxes, Instances
    from diffusiondet import add_diffusiondet_config, add_mobilenetv4_config
    from diffusiondet.head import DynamicHead
    from diffusiondet.util.model_ema import add_model_ema_configs

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    def seed():
        torch.manual_seed(40244023)
        np.random.seed(40244023)

    def configuration(experiment_id):
        cfg = get_cfg()
        add_diffusiondet_config(cfg)
        add_mobilenetv4_config(cfg)
        add_model_ema_configs(cfg)
        cfg.merge_from_file(str(source / f"configs/experiments/lpi/{experiment_id}.yaml"))
        cfg.MODEL.DEVICE = "cpu"
        cfg.MODEL.TIMM.PRETRAINED = False
        cfg.MODEL.WEIGHTS = ""
        cfg.MODEL.DiffusionDet.NUM_PROPOSALS = 32
        return cfg

    results = {"models": {}, "heads": {}, "simulation": {}}
    for experiment_id in ("lpi-000", "lpi-001", "lpi-002"):
        seed()
        cfg = configuration(experiment_id)
        model = build_model(cfg)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
        record = {"initial_state": tensor_hash(model.state_dict()), "training": {}}
        for all_noise in (False, True):
            seed()
            batch = []
            for index in range(2):
                instances = Instances((128, 128))
                positive = not all_noise and index == 0
                instances.gt_boxes = Boxes(
                    torch.tensor([[16.0, 20.0, 75.0, 88.0]]) if positive else torch.empty(0, 4)
                )
                instances.gt_classes = torch.tensor([2] if positive else [], dtype=torch.int64)
                batch.append({"image": torch.rand(3, 128, 128) * 255, "instances": instances})
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = model(batch)
            sum(losses.values()).backward()
            gradients = {
                name: parameter.grad
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            training = {
                "losses": tensor_hash(losses),
                "gradients": tensor_hash(gradients),
                "rng": tensor_hash(torch.get_rng_state()),
            }
            optimizer.step()
            training["updated_state"] = tensor_hash(model.state_dict())
            record["training"]["noise" if all_noise else "mixed"] = training
        model.eval()
        record["inference"] = {}
        for steps, mode in (
            (1, "legacy_nonfinal"),
            (2, "legacy_nonfinal"),
            (2, "final_only"),
            (2, "all_steps"),
        ):
            seed()
            model.sampling_timesteps = steps
            model.ensemble_mode = mode
            model.use_ensemble = mode != "final_only"
            batch = [
                {"image": torch.rand(3, 128, 128) * 255, "height": 128, "width": 128}
                for _ in range(2)
            ]
            with torch.no_grad():
                predictions = model(batch)
            record["inference"][f"{steps}/{mode}"] = {
                "predictions": [
                    tensor_hash(
                        row["instances"].get_fields()
                        | {"pred_boxes": row["instances"].pred_boxes.tensor}
                    )
                    for row in predictions
                ],
                "rng": tensor_hash(torch.get_rng_state()),
            }
        seed()
        student_logits = torch.randn(2, 32, 5, requires_grad=True)
        student_boxes = torch.rand(2, 32, 4, requires_grad=True)
        teacher_logits = torch.randn(2, 32, 5, requires_grad=True)
        teacher_boxes = torch.rand(2, 32, 4, requires_grad=True)
        distillation = model._distillation_losses(
            student_logits,
            student_boxes,
            teacher_logits.detach(),
            teacher_boxes.detach(),
            torch.full((2, 4), 128.0),
        )
        sum(distillation.values()).backward()
        record["distillation"] = {
            "losses": tensor_hash(distillation),
            "student_gradients": tensor_hash([student_logits.grad, student_boxes.grad]),
            "teacher_gradients": tensor_hash([teacher_logits.grad, teacher_boxes.grad]),
        }
        results["models"][experiment_id] = record
        del model, optimizer, gradients, record

    for mode in ("none", "full", "heavy"):
        seed()
        cfg = configuration("lpi-002")
        cfg.MODEL.DiffusionDet.HEAD_SHARING = mode
        head = DynamicHead(
            cfg, {f"p{i}": ShapeSpec(channels=128, stride=2**i) for i in range(2, 6)}
        )
        features = [torch.randn(2, 128, 32 // 2**i, 32 // 2**i) for i in range(4)]
        boxes = torch.tensor([4.0, 5.0, 92.0, 98.0]).repeat(2, 8, 1)
        logits, coordinates = head(features, boxes, torch.tensor([10, 999]), None)
        (logits.square().mean() + coordinates.mean()).backward()
        results["heads"][mode] = {
            "state": tensor_hash(head.state_dict()),
            "outputs": tensor_hash([logits, coordinates]),
            "gradients": tensor_hash({name: p.grad for name, p in head.named_parameters()}),
            "rng": tensor_hash(torch.get_rng_state()),
        }

    sys.path.insert(0, str(source / "dataser_process"))
    from lpi_sim.common import load_config
    from lpi_sim.generation import generate_job, shard_path
    from lpi_sim.planning import plan_jobs
    from lpi_sim.signals import parameters, waveform, noisy_scene
    from lpi_sim.time_frequency import Spectrogram, energy_bbox, png_bytes, yolo_text

    cfg = load_config("dataser_process/configs/lpi5_v1.yaml")
    transform = Spectrogram(cfg)
    job = {"scene_id": "equivalence-five", "classes": list(range(5)), "variants": [0] * 5}
    params = parameters(cfg, job, 0)
    waves = [waveform(p, cfg) for p in params]
    boxes = [energy_bbox(transform.power(w), cfg) for w in waves]

    def array_hash(array):
        return hashlib.sha256(array.tobytes()).hexdigest()

    results["simulation"]["parameters"] = params
    results["simulation"]["waveforms"] = [array_hash(w) for w in waves]
    results["simulation"]["boxes"] = boxes
    results["simulation"]["labels"] = yolo_text(
        [{"category_id": i + 1, "bbox": b} for i, b in enumerate(boxes)], 640
    )
    for snr in range(-10, 11, 2):
        received, measurement = noisy_scene(waves, params, cfg, 40244023, snr)
        image, stats = transform.render(transform.power(received, agc=True))
        results["simulation"][str(snr)] = {
            "iq": array_hash(received),
            "measurement": measurement,
            "png": hashlib.sha256(png_bytes(image)).hexdigest(),
            "stats": stats,
        }
    noise, measurement = noisy_scene([], [], cfg, 40244023, None)
    results["simulation"]["noise"] = {"iq": array_hash(noise), "measurement": measurement}
    results["simulation"]["planning"] = hashlib.sha256(
        json.dumps(plan_jobs(cfg), sort_keys=True).encode()
    ).hexdigest()
    # 同时验证真实的重叠拒绝采样与分片导出；避免只比较孤立物理函数。
    # 两个干净场景各展开完整11档SNR，全部写在临时目录并自动清理。
    import tempfile

    jobs = plan_jobs(cfg)
    for overlap in (False, True):
        job = next(j for j in jobs if len(j["classes"]) == 2 and j["force_overlap"] == overlap)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            generate_job((cfg, output, job, False))
            record = json.loads(shard_path(output, job).read_text())
            results["simulation"]["overlap" if overlap else "free_scene"] = record
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    results = capture(args.source.resolve())
    args.capture.parent.mkdir(parents=True, exist_ok=True)
    args.capture.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        if results != baseline:
            mismatches = [
                f"{group}/{key}"
                for group in results
                for key in results[group]
                if results[group][key] != baseline[group].get(key)
            ]
            raise RuntimeError("执行结果不等价：" + ", ".join(mismatches))
        print("所有输出、逐项损失、梯度、优化更新、RNG、仿真与标签均逐字节一致。")
    else:
        print("改前对照已保存：", args.capture)


if __name__ == "__main__":
    main()
