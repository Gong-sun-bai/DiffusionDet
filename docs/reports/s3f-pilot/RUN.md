# S3F 运行指南

在仓库根目录使用 [Difdet 环境](../../../README.md#1-环境配置与安装)。须能加载 timm 的 MobileNetV4-Conv-Small 通用预训练权重。项目原先的 LPI_COCO、旧权重和旧训练目录均无需使用。每个数据规模只生成一次。

## 标准筛选

```bash
git switch experiment/s3f-generalization-pilot
conda activate Difdet
python -m tools.s3f plan --profile pilot
python -m tools.s3f prepare --profile pilot --workers 4
OMP_NUM_THREADS=1 python -m tools.s3f.smoke
python -m tools.s3f screen --study s3f01 --gpus 0
```

- 上述命令适用于单卡。多卡时把最后一项改成 `--gpus 0,1`，每块同型号可见 GPU 同时只跑一个实验。pilot 和 full 训练沿用 20 GiB 可用显存预检，FP32。显存不足时不自动改 Batch。数据生成的 workers 与 GPU 并发数相互独立。
- pilot 的每组预算为 12 epoch、Batch 12、1,152 次更新、学习率 3.36e-5、预热 96 步。14 组共 16,128 次更新，两个校正对照复用权重。对应配置见 [train.py](../../../tools/s3f/train.py)。灰度图按三个相同通道输入，预训练骨干、FPN、共享头和数据顺序成对核验。
- 数据在 `.cache/s3f/<profile>`。独立运行目录 `runs/s3f/s3f01/pilot/` 含源码快照、配置与权重指纹、训练日志、最终权重、阈值、逐场景统计和阶段判定。使用新的 study 名可做独立复验。相同 stage 完成后禁止重写。中断后以原命令追加 `--resume`，核对源码、数据和权重。pilot 每 384 步和 full 每 8,250 步保存恢复点。未生成恢复点的中断运行须换新 study。

每次读本阶段 JSON 的 `selected`、`comparisons` 和 `failed`。若名单为空则停止。下列命令只对通过前一阶段的方案生效。

```bash
python -m tools.s3f replicate --study s3f01 --gpus 0
python -m tools.s3f confirm --study s3f01 --gpus 0
```

复验补齐 40244023、40244024、40244025 三个种子。确认不重复训练，原封使用每组的校准值。若入选 rank 或 rank_center，`interaction` 记录两种训练方式对行校正的不同响应。计算额外对照不会扩充晋级名单。

## 通过确认后执行全量训练

在同一 study 下生成新的独立数据。全量每组每种子使用 200 epoch、Batch 24、330,000 步、预热 1,042 步，里程碑为 231,000 和 297,000。每次启动一项正式训练，预留数据、恢复点和模型空间。仅示例第一项。

```bash
python -m tools.s3f prepare --profile full --workers 4
python -m tools.s3f full --profile full --study s3f01 --arm flow --seed 40244023 --gpus 0
```

对 flow 和 `confirm.json` 中唯一入选方案分别运行三个种子。若入选 rank_center，用 rank 训练，若入选 flow_center，复用 flow 即可。所有所需权重齐备后才允许执行 `python -m tools.s3f test --profile full --study s3f01 --gpus 0`。正式结果记录在 `runs/s3f/s3f01/full/test.json`。新数据分布和历史 99,000 图不同，不能将两者的 AP 直接相减。

## 复现本次云端 CPU 诊断

实际环境为 Python 3.12、PyTorch 2.7.1+cpu、TorchVision 0.22.1+cpu、timm 1.0.24，本仓库 Detectron2 CPU 扩展。训练实际以五个并行进程分批完成，评价和训练分开调度。下方统一入口将每组训练和评价顺次执行。进程数按内存调整，不能据此比较计时。更换 PyTorch、SciPy 或图像编码版本可能改变数据哈希或数值。

```bash
python -m tools.s3f prepare --profile cpu --workers 5
python -m tools.s3f screen --profile cpu --study check01 --workers 5
export OMP_NUM_THREADS=1
work=runs/s3f/check01/cpu
python -m tools.s3f.center "$work"
python -m tools.s3f.probe "$work"
python -m tools.s3f.export_cpu "$work" "$work/report"
```

诊断组为 160×160、24 个候选、两级共享头、Batch 6、8 epoch，每组 320 次更新，学习率 2e-4、预热 24 步。训练包含 50 个信号场景与 40 个空窗。它只运行 screen，不能启动 replicate、confirm 或 full。见[实验结论](README.md)。
