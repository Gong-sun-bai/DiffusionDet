# 轻量化 DiffusionDet：LPI 雷达时频信号检测

**实验分支**　[S3F 泛化研究与首轮诊断](docs/reports/s3f-pilot/README.md) · [小规模数据、并行筛选和全量训练命令](docs/reports/s3f-pilot/RUN.md)。CPU 数据只用于诊断，正式结论仍以原六模型为准。

面向 LFM、NLFM、BPSK、BFSK、Frank 五类 LPI 雷达信号，保留 DiffusionDet 的框空间扩散检测框架，采用预训练 RepViT / MobileNetV4、窄 FPN 和六级共享动态头降低模型体量。当前 RepViT 方案以 **9.44M 参数达到统一 test AP 93.5208%**；结果基于单训练种子与本地仿真数据，下一阶段开展方法论重新设计，寻找创新点。

## 1. 环境配置与安装

面向 Linux x86\_64、Conda 和 NVIDIA GPU。从仓库根目录执行；需可用 C++ 编译器，训练入口要求 **至少 20 GiB 可用显存**。数据与训练权重不随仓库提供，安装完成后仍须准备本地产物。

```bash
git clone https://github.com/Gong-sun-bai/DiffusionDet.git
cd DiffusionDet
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -f environment.yml
conda activate Difdet
export PYTHONNOUSERSITE=1
MAX_JOBS=2 python tools/build_detectron2_extension.py build_ext --inplace
python -c "import torch, torchvision, fvcore, pycocotools, timm; print(torch.__version__, torchvision.__version__, timm.__version__); assert torch.cuda.is_available()"
python -c "import detectron2; from detectron2 import _C; print(detectron2.__file__, _C.__file__)"
```

Difdet 固定 Python 3.10.19、PyTorch `2.10.0+cu128`、TorchVision `0.25.0+cu128`、timm `1.0.24`。本仓库 Detectron2 扩展以 CPU 模式构建；普通 ROIAlign / NMS 使用 TorchVision CUDA 实现。

YOLO 对比使用独立环境：

```bash
conda env create -f environment-yolo.yml
conda activate yolo
export PYTHONNOUSERSITE=1
python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__); assert torch.cuda.is_available()"
conda activate Difdet
export DIFFUSIONDET_PYTHON="$(conda run -n Difdet python -c 'import sys; print(sys.executable)')"
export YOLO_PYTHON="$(conda run -n yolo python -c 'import sys; print(sys.executable)')"
```

YOLO 固定 PyTorch `2.9.1+cu128`、TorchVision `0.24.1+cu128`、Ultralytics `8.4.91`。入口优先使用上述两个变量，否则解析对应 Conda 环境；两种环境分别执行各自模型，统一指标由 Difdet 计算。

## 2. 目录结构

```text
DiffusionDet/
├── diffusiondet/       # 检测器、骨干适配、动态头、损失与数据映射
├── detectron2/         # 随仓库保留的检测训练基础设施
├── configs/            # LPI 模型、历史实验与上游配置
├── dataser_process/    # 雷达波形、时频图与 COCO/YOLO 标签生成
├── tools/              # 实验预检、训练、评价、汇总与核验入口
├── tests/              # 模型、实验保护和评价协议测试
├── docs/               # 实验日志、数据定义、研究分析及历史附件
├── LPI_COCO/           # 本地五类雷达数据，不入 Git
├── runs/               # 本地训练权重、源码快照与评价产物，不入 Git
├── train_net.py        # DiffusionDet 训练与原生评价
├── demo.py             # 图片 / 目录推理与框图、JSON 导出
├── summary.json        # 纳入 Git 的统一实验索引
└── AGENTS.md           # AI 项目地图与操作规范
```

## 3. 数据准备

将本地完整 `LPI_COCO` 放在仓库根目录，保留生成清单和标注；不要重新划分已有数据。

```text
LPI_COCO/
├── images/{train,val,test}/
├── annotations/instances_{train,val,test}.json
├── labels/{train,val,test}/
├── dataset.yaml
└── dataset_manifest.json
```

共 99,000 张图、237,600 个框，train / val / test 为 39,600 / 9,900 / 49,500，含 10% 纯噪声。COCO 类别 ID `1–5` 依次为 LFM、NLFM、BPSK、BFSK、Frank。

```bash
python dataser_process/generate_lpi_dataset.py --verify
python tools/validate_experiment_configs.py
```

波形、SNR、能量框与场景隔离定义见[数据集说明](docs/数据集说明.md)。

## 4. 快速开始

以下命令均在 Difdet 环境、仓库根目录执行。首次训练需联网获取通用预训练权重。已完成的六模型受保护，新实验先创建独立配置。示例 `lpi-005` 使用前须确认尚未占用。

```bash
python tools/new_lpi_experiment.py --from lpi-001 --id lpi-005
bash tools/train_lpi.sh lpi-005 --check-only
bash tools/train_lpi.sh lpi-005
```

未完成且已有可恢复权重的实验使用 `bash tools/train_lpi.sh lpi-005 --resume`。OOM 会停止，不自动降低 Batch；更改训练配方应创建新 ID。默认保存未提交源码快照，`--require-clean-git` 可启用严格模式。

训练完成后使用 best 权重统一评价，依次执行 val 预测、阈值冻结、test 预测与分 SNR 统计：

```bash
bash tools/evaluate_lpi.sh lpi-005
```

报告位于对应运行的 `evaluations/<UTC时间戳>/report/`。历史目录迁移可显式传 `--run-dir`，入口会核对身份、冻结配置与配置指纹。

对单图或目录导出检测框图与 JSON：

```bash
python demo.py --config-file configs/experiments/lpi/lpi-005.yaml \
  --weights runs/lpi/lpi-005__repvit-m09-shared-img640-bs16-ep200-seed40244023/model_best.pth \
  --input LPI_COCO/images/test/000049501.png \
  --output runs/demo/lpi-005-single
```

将 `--input` 替换为图片目录即可批量推理；输出目录不得包含同名产物。该展示阈值不等同于论文中由 val 冻结的工作点。

只验证短训练、空标注反传及评价链路时，使用独立测试 ID，执行前核对[实验索引](summary.json)和实际目录：

```bash
python tools/smoke_lpi.py lpi-001 --test-id lpi-test-017 --iterations 2
```

测试指标不进入正式排名。新 YOLO 实验可从 `yolo-lpi-001` 创建 `yolo-lpi-004`，再通过相同训练 / 评价入口执行。

框传输由 `MODEL.DiffusionDet.TRANSPORT` 选择，默认使用 `diffusion`。通过短训留出确认的单步 Flow 配方已冻结为待启动的 `lpi-004`。 [正式配置](configs/experiments/lpi/lpi-004.yaml) · [短训分析与训练指令](docs/reports/lpi-flow-matching/README.md)

## 5. 核心结果

六模型均完成 200 epochs。下表固定采用各自 best 的统一 **test** 评价；Pd / F1 使用 val 冻结的 f1 工作点，参数为融合前 `model.parameters()`（含冻结参数、不含 buffers）。

<!-- experiment-summary:lpi:start -->

| 实验 ID        | 模型          |         参数量 | test AP / % |  Pd / % |  F1 / % |
| ------------ | ----------- | ----------: | ----------: | ------: | ------: |
| lpi-000      | R50         | 110,557,686 |     92.4616 | 98.8510 | 98.4536 |
| lpi-001      | RepViT      |   9,438,953 |     93.5208 | 99.0606 | 99.0890 |
| lpi-002      | MobileNetV4 |   6,038,121 |     93.4801 | 98.7929 | 98.9082 |
| yolo-lpi-001 | YOLO26n     |   2,505,750 |     89.6468 | 93.2685 | 95.2820 |
| yolo-lpi-002 | YOLO11n     |   2,590,815 |     89.5376 | 95.0185 | 95.4903 |
| yolo-lpi-003 | YOLOv8n     |   3,011,823 |     89.1073 | 94.6599 | 95.3676 |

<!-- experiment-summary:lpi:end -->

六者在 f1 工作点均为背景虚警窗 `0/4950`，单侧 95% 上限为 `0.0006050153`，不能认证 `Pfa < 10⁻⁶`。完整分 SNR / 类别结果与固定评价批次见[六模型报告](docs/reports/lpi-six-models-20261013/README.md)；实验选择与限制见[分析文档](docs/改进过程与实验结果分析.md)。

## 6. 待办与已知问题

* 开展跨种子复现与模块消融，区分骨干、宽度、共享头的独立作用。

* 补充真实雷达数据泛化与独立背景窗证据；当前未认证极低虚警率，也无端侧速度结论。

* 本机 PANDA 历史目录缺失，历史迁移核验会报告失败；保留缺失证据说明，不补造目录。

* 旧预测保留原实现指纹；源码变化后 `--reuse` 仍严格核验，不能直接复用不匹配的旧预测。

## 7. 文档导航、来源与许可

[实验日志](docs/实验日志.md)查进展与逐项溯源；[数据集说明](docs/数据集说明.md)查数据定义；[研究分析](docs/改进过程与实验结果分析.md)查问题、方案和证据；[AGENTS](AGENTS.md)供 AI 导航；[旧文档归档](docs/archive/20261119/index.md)保留完整历史。

索引刷新：`python tools/summarize_experiments.py --refresh`；只读检查使用 `--check`；显式更新本页及日志的结果表使用 `--update-docs`。训练与评价结束会自动刷新索引，不自动提交 Git，也不自动改写人工分析。

本项目基于 [DiffusionDet](https://github.com/ShoufaChen/DiffusionDet)、Detectron2 等开源工作，保留源码署名，使用 [CC-BY-NC 4.0 许可证](LICENSE)。原生方法引用：

```bibtex
@article{chen2022diffusiondet,
  title={DiffusionDet: Diffusion Model for Object Detection},
  author={Chen, Shoufa and Sun, Peize and Song, Yibing and Luo, Ping},
  journal={arXiv preprint arXiv:2211.09788},
  year={2022}
}
```
