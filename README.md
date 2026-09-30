## DiffusionDet: Diffusion Model for Object Detection

**DiffusionDet is the first work of diffusion model for object detection.**

![](teaser.png)


> [**DiffusionDet: Diffusion Model for Object Detection**](https://arxiv.org/abs/2211.09788)               
> [Shoufa Chen](https://www.shoufachen.com/), [Peize Sun](https://peizesun.github.io/), [Yibing Song](https://ybsong00.github.io/), [Ping Luo](http://luoping.me/)                 
> *[arXiv 2211.09788](https://arxiv.org/abs/2211.09788)* 

## Updates
- (11/2022) Code is released.

## Models
Method | Box AP (1 step) | Box AP (4 step) | Download
--- |:---:|:---:|:---:
[COCO-Res50](configs/diffdet.coco.res50.yaml) | 45.5 | 46.1 | [model](https://github.com/ShoufaChen/DiffusionDet/releases/download/v0.1/diffdet_coco_res50.pth)
[COCO-Res101](configs/diffdet.coco.res101.yaml) | 46.6 | 46.9 | [model](https://github.com/ShoufaChen/DiffusionDet/releases/download/v0.1/diffdet_coco_res101.pth)
[COCO-SwinBase](configs/diffdet.coco.swinbase.yaml) | 52.3 | 52.7 | [model](https://github.com/ShoufaChen/DiffusionDet/releases/download/v0.1/diffdet_coco_swinbase.pth)
[LVIS-Res50](configs/diffdet.lvis.res50.yaml) | 30.4 | 31.8 | [model](https://github.com/ShoufaChen/DiffusionDet/releases/download/v0.1/diffdet_lvis_res50.pth)
[LVIS-Res101](configs/diffdet.lvis.res101.yaml) | 31.9 | 32.9 | [model](https://github.com/ShoufaChen/DiffusionDet/releases/download/v0.1/diffdet_lvis_res101.pth)
[LVIS-SwinBase](configs/diffdet.lvis.swinbase.yaml) | 40.6 | 41.9 | [model](https://github.com/ShoufaChen/DiffusionDet/releases/download/v0.1/diffdet_lvis_swinbase.pth)


## Getting Started

The installation instruction and usage are in [Getting Started with DiffusionDet](GETTING_STARTED.md).

## 本地实验工作流

五类雷达信号仿真数据生成入口为 `dataser_process/generate_lpi_dataset.py`。
默认生成 99,000 张 LFM/NLFM/BPSK/BFSK/Frank 时频图，覆盖 −10～10 dB 的 11 档 SNR，
输出同源 COCO/YOLO 标注到与现有数据集并列的 `LPI_COCO/`。
一键生成、独立预览、断点续生成和评价口径见
[雷达信号仿真数据集说明](dataser_process/雷达信号仿真数据集说明.md)。2026-09-12 正式全量 99,000 张图片、237,600 个框已通过只读核验，尚未接入五模型训练；实际检查结果见说明第 10 节。

本仓库的 SAR/PANDA 研究分支使用严格的实验元数据和自动输出目录。开始工作前请先阅读：

- [RTX 2080 Ti 基线复现记录](docs/RTX2080Ti基线复现记录.md)
- [项目交接与重启指南](docs/项目交接与重启指南.md)
- [实验日志](docs/实验日志.md)
- [DiffusionDet 网络结构与代码阅读指南](docs/DiffusionDet网络结构与代码阅读指南.md)
- [Codex 项目上下文](AGENTS.md)

当前工作站已创建 `Difdet` 环境，完成 Batch 16、20 iter 的 `sar-test-001`
冒烟训练、`sar-005` 多尺度训练、`sar-006` 固定 256 训练，以及
`sar-007`～`sar-014` 的 10M 以下分层筛选。首次恢复环境时执行：

```bash
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda env config vars set PYTHONNOUSERSITE=1 -n Difdet
conda activate Difdet
python tools/build_detectron2_extension.py build_ext --inplace
```

本地实验配置的继承关系如下：

```text
configs/
├── Base-DiffusionDet.yaml                         # DiffusionDet 公共默认值
├── machine/
│   ├── Rtx2080ti-Base-DiffusionDet.yaml           # R18 基线公共父配置
│   └── Rtx2080ti-SAR-Under10M.yaml                # 10M 以下筛选/全量公共协议
└── experiments/
    ├── panda/panda-000.yaml
    └── sar_ship/
        ├── sar-000.yaml ... sar-004.yaml          # 独立、历史只读配置
        ├── sar-005.yaml                           # 固定种子多尺度实验
        ├── sar-006-fixed256.yaml                  # 已完成的固定 256 可重复基线
        ├── sar-007-*.yaml ... sar-014-*.yaml      # 已完成的 20k/50k screening
        ├── sar-015-*.yaml、sar-016-*.yaml         # 两名待运行正式全量配置
        └── sar-test-001-smoke.yaml                # 已完成的本机训练冒烟
```

RTX 2080 Ti 的 R18/FPN128 模型、SAR 数据集、固定种子、Batch、学习率、
训练长度、milestones、worker 和 AMP 公共值集中在
`configs/machine/Rtx2080ti-Base-DiffusionDet.yaml`。本机实验应直接继承该
父配置并只覆盖实验差异；Batch 改变时的联动缩放规范见复现记录。

复评固定 256 基线的最佳权重：

```bash
python train_net.py --num-gpus 1 \
  --config-file configs/experiments/sar_ship/sar-006-fixed256.yaml \
  --eval-only \
  MODEL.WEIGHTS runs/sar_ship/sar-006__r18-fpn128-h128-bs25-it254264-fixed256-seed40244023/model_best.pth
```

入口会根据 `EXPERIMENT.*` 自动写入
`runs/<dataset>/<ID>__<NAME>/`。新训练禁止复用非空目录；恢复必须传
`--resume` 且存在有效的 `last_checkpoint`。

训练期间默认每 200 iter 原子更新结果目录中的 `results.png`，并在周期
验证和训练结束后强制刷新。图片统一展示总损失、分类/L1/GIoU 主头损失、
学习率、迭代耗时以及已有的 bbox AP。可通过
`TRAINING_PLOTS.ENABLED` 和 `TRAINING_PLOTS.PERIOD` 关闭或调整频率。
为旧结果目录补图：

```bash
python tools/generate_training_plots.py \
  runs/sar_ship/sar-001__r18-fpn128-h128-bs16-it397288-scratch
```

补图只读取 `metrics.json` 和可选的 `config.yaml`，不会改写原始日志、
权重或实验状态。历史实验通常只在训练结束时评估一次，因此 AP 面板会显示
最终单点，而不是伪造连续验证曲线。

评估必须在命令行显式指定 `model_final.pth`、`model_latest.pth` 或
`model_best.pth`，结果自动进入原实验的时间戳子目录：

```bash
python train_net.py --num-gpus 1 \
  --config-file configs/experiments/sar_ship/sar-001.yaml \
  --eval-only \
  MODEL.WEIGHTS runs/sar_ship/sar-001__r18-fpn128-h128-bs16-it397288-scratch/model_final.pth
```

`inference/instances_predictions.pth` 是预测缓存，不是模型权重。

`sar-006` 在保持 `sar-005` 的种子、Batch、学习率和步数时恢复固定 256
输入，最佳 `AP=67.7707`，相对多尺度 `sar-005` 提高 8.93 AP，现为可重复
SAR 基线。10M 以下 screening 中，`sar-013`（RepViT-M0.9，9.44M）50k
达到 `AP=61.9773`，`sar-012`（MobileNetV4-Conv-Small，6.04M）50k 达到
`AP=57.3590`；两者仍需完整训练和新种子复核。

提交当前筛选代码与文档后，使用普通训练入口逐个运行正式实验。先运行精度优先的 `sar-015`：

```bash
python train_net.py --num-gpus 1 \
  --config-file configs/experiments/sar_ship/sar-015-under10m-repvit-full-seed40244023.yaml
```

待其完成并人工分析后，再决定是否单独运行 `sar-016`：

```bash
python train_net.py --num-gpus 1 \
  --config-file configs/experiments/sar_ship/sar-016-under10m-timm-mnv4-full-seed40244023.yaml
```

下一未占用正式编号为 `sar-017`，下一测试编号为 `sar-test-002`。所有结果只保存在被 Git 忽略的 `runs/`。


## License

This project is under the CC-BY-NC 4.0 license. See [LICENSE](LICENSE) for details.


## Citing DiffusionDet

If you use DiffusionDet in your research or wish to refer to the baseline results published here, please use the following BibTeX entry.

```BibTeX
@article{chen2022diffusiondet,
      title={DiffusionDet: Diffusion Model for Object Detection},
      author={Chen, Shoufa and Sun, Peize and Song, Yibing and Luo, Ping},
      journal={arXiv preprint arXiv:2211.09788},
      year={2022}
}
```

## LPI 五类雷达检测

**2026-09-30 原始基线接入**：原五模型训练均已完成（用户提供）；YOLO26 的统一评价状态本轮未核验。新增 `lpi-000` 原始 R50 基线，正式状态为 **planned：待训练，冒烟通过**。 `lpi-000` 使用 ImageNet 预训练 ResNet-50、FPN/HIDDEN=256、六级独立动态头、500 proposals，无共享、无蒸馏、单步采样，参数量为 **110,557,686**（`model.parameters()`，含冻结参数、不含 buffers）。沿用原始 `FREEZE_AT=2`、LPI 五类、固定 640、无增强、保留空标注、FP32、种子 40244023。实测选定 Batch 12；200 epoch 对应 660,000 iter，LR=1.68e-5、warmup=2083、STEPS=(462000,594000)，每 16,500 iter（5 epoch）验证并保存 latest/best。

```bash
bash tools/train_lpi.sh lpi-000 --check-only
bash tools/train_lpi.sh lpi-000
# 仅恢复未完成的同配置训练时使用：
bash tools/train_lpi.sh lpi-000 --resume
# 正式训练完成后独立执行：
bash tools/evaluate_lpi.sh lpi-000
```

容量与冒烟证据、初始化记录说明见 [实验日志](docs/实验日志.md) 第 6.14 节。

**原五模型接入与结果记录（历史状态，当前训练状态以上述 2026-09-30 更新为准）**：已提供 RepViT-M0.9、MobileNetV4-Conv-Small、YOLO26n、YOLO11n、YOLOv8n 的独立配置与训练/分 SNR 评价入口。默认固定 640、200 epoch、保留纯噪声；本机容量测试后的 Batch 依次为 16/24/72/80/96；正式训练尚未启动。六模型全部命令和评价口径见 [实验日志第 5.8 节](docs/实验日志.md#58-lpi-五类雷达六模型一键训练与分-snr-验证)。

```bash
bash tools/train_lpi.sh lpi-001
bash tools/evaluate_lpi.sh lpi-001
```

允许先训练验证再提交；训练自动保存源码快照与 Git 状态（可用 `--require-clean-git` 启用严格检查）。验证自动完成验证集选阈值、测试集推理及逐 SNR/逐类报告。4,950 个测试噪声窗零虚警仍不能证明 Pfa < 10⁻⁶，报告同时提供单侧 95% 上限。
