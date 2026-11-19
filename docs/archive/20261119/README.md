# DiffusionDet 本地研究仓库

基于 [DiffusionDet](https://github.com/ShoufaChen/DiffusionDet) 的研究分支，保留框空间扩散检测框架，研究 SAR 船舶检测与五类 LPI 雷达时频检测中的精度、参数量和误检取舍。轻量方案使用标准预训练 RepViT/MobileNetV4、FPN/HIDDEN128 和六级共享动态头。

截至 **2026-10-13**，LPI 六模型均完成200epoch与best统一val/test评价：R50、RepViT、MobileNetV4、YOLO26n、YOLO11n、YOLOv8n的test AP分别为92.4616%、93.5208%、93.4801%、89.6468%、89.5376%、89.1073%。两个轻量DiffusionDet相对R50减少91.46%/94.54%参数，但仍大于nano YOLO；结果仅覆盖单训练种子和当前仿真协议。

## 文档入口

- [实验日志](docs/实验日志.md)：当前状态、全部实验ID/结果、环境恢复、训练与评价命令、历史记录。
- [数据集说明](docs/数据集说明.md)：SAR/PANDA/LPI目录、注册和桥接，雷达波形、噪声、STFT、标注、划分及预览。
- [改进过程与实验结果分析](docs/改进过程与实验结果分析.md)：从上游到当前的研究过程、网络与代码、淘汰方案、六模型分析和论文写作。
- [原始研究问题](../../question.md)：用户问题和本轮要求。
- [AGENTS.md](AGENTS.md)：代码协作、实验保护及验证规则。

报告资源：[六模型固定汇总与图表](../../reports/lpi-six-models-20261013/README.md)；[2026-09-28四模型历史截点](../../reports/lpi-four-models-20260928/README.md)。历史报告不作为当前进度页。

## 从数据到论文的代码入口

```text
dataser_process/generate_lpi_dataset.py
  → lpi_sim/{planning,signals,time_frequency,generation,validation,workflow}
  → 冻结 LPI_COCO：图片、COCO/YOLO标签、场景元数据、质量清单

train_net.py（SAR/PANDA）
tools/train_lpi.sh → lpi_train.py（LPI环境分流与预检）
  → Difdet：lpi_diffusion_train.py → train_net.Trainer
      → DatasetMapper → backbone/FPN → DiffusionDet → DynamicHead → loss
  → yolo：lpi_yolo.LpiDetectionTrainer
  → latest / best、配置、初始化来源、源码快照与训练记录

tools/evaluate_lpi.sh → lpi_evaluate.py
  → lpi_predict.py：best逐图推理并检查完整覆盖
  → lpi_metrics.py：val冻结阈值 → test AP/Pd/FP_obj/背景Pfa
  → report_lpi_results.py：核验固定历史评价，生成论文表格与图
```

| 目录/入口 | 职责 |
| --- | --- |
| `diffusiondet/` | 原生检测器、动态头、损失；本地骨干、共享/采样/蒸馏扩展；训练hooks |
| `detectron2/` | 内置框架；ResNet与原生FPN；禁止为整理批量重写框架 |
| `configs/experiments/` | 本地正式/历史/筛选实验；配置控制模型行为 |
| `configs/yolo/` | 独立YOLO实验配置；SAR与LPI编号分开 |
| `tools/` | 数据桥接、训练/评价保障、容量与冒烟、报告和验证 |
| `tests/`、`dataser_process/tests/` | 实验保护、模型扩展、评价统计和仿真不变量 |
| `experiment_manager.py` | 元数据、目录保护、运行清单生命周期 |
| `runs/`、数据集、`.cache/` | 本地产物，被Git忽略 |

代码中文注释区分原生流程、本地改进与实验保障，并与分析文档对应。`mobilenetv4.py`是本地历史结构，`timm_backbone.py`是标准预训练适配器，二者不能混用权重。低秩代码保留作未接入训练的研究草稿。

## 环境与只读检查

DiffusionDet训练、评估及统一COCOeval使用`/home/troy/anaconda3/envs/Difdet`，PyTorch2.10.0+cu128、TorchVision0.25.0+cu128；YOLO使用独立`/home/troy/anaconda3/envs/yolo`，PyTorch2.9.1+cu128、Ultralytics8.4.91。完整创建与扩展恢复见实验日志第5章，不能假定当前shell已激活环境。

```bash
source /home/troy/anaconda3/etc/profile.d/conda.sh
conda activate Difdet
export PYTHONNOUSERSITE=1
python -c "import torch, torchvision, fvcore, pycocotools, timm; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -c "import detectron2; from detectron2 import _C; print(detectron2.__file__, _C.__file__, _C.has_cuda())"
python tools/validate_experiment_configs.py
python tools/prepare_sar_yolo_dataset.py --check-only
python -m unittest discover -s tests -p 'test_*.py'
python -m unittest discover -s dataser_process/tests -p 'test_*.py'
```

历史迁移完整检查仍为`python3 tools/migrate_historical_runs.py --verify`；本机缺失`panda-000`结果目录，因此当前会失败，不能静默跳过或伪造历史证据。该缺失与模型逻辑测试分别报告。

## 运行与汇总

下面展示命令语法。已完成的正式ID不得重跑、恢复或延长；新训练必须先新建配置/ID。LPI逐个启动，允许未提交源码但自动保存快照，不能绕过LPI适配直接使用通用YOLO命令。

```bash
# 仅预检（实际训练去掉--check-only；须使用尚未完成的新ID）。
bash tools/train_lpi.sh lpi-000 --check-only
# 对best做一次新时间戳评价时使用；会执行完整val/test推理。
bash tools/evaluate_lpi.sh lpi-000
# 已有固定汇总的论文图表，无训练或推理。
PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python tools/report_lpi_results.py
```

评估必须加载模型权重，`inference/instances_predictions.pth`是预测列表。恢复未完成DiffusionDet使用latest及原目录的`last_checkpoint`；best用于主结果评价。模型、数据和历史冻结文件均不提交Git，仓库整理不改写这些产物。

## 上游来源与许可

本项目基于Detectron2、Sparse R-CNN和denoising-diffusion-pytorch，保留原作者源码署名。DiffusionDet使用[CC-BY-NC 4.0许可证](../../../LICENSE)。引用原生方法：

```bibtex
@article{chen2022diffusiondet,
      title={DiffusionDet: Diffusion Model for Object Detection},
      author={Chen, Shoufa and Sun, Peize and Song, Yibing and Luo, Ping},
      journal={arXiv preprint arXiv:2211.09788},
      year={2022}
}
```

MobileNetV4、RepViT与其他研究候选引用及其实际采用范围见分析文档第10章。上游COCO/LVIS配置、demo和预训练接口保留；本地结果不与上游论文数值混作同任务对比。
