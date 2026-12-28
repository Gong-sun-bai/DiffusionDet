# AI 项目入口：DiffusionDet / LPI

适用于全仓库。默认简体中文协作；命令、路径、配置键与代码标识符保留原文。

## 先读什么

1. 读本文件与根 [summary.json](summary.json)：了解目标、模块、当前状态、实验 ID 和证据位置。
2. 按任务阅读：上手看 [README](README.md)，数据看[数据集说明](docs/数据集说明.md)，研究看[分析文档](docs/改进过程与实验结果分析.md)，事实与规则看[实验日志](docs/实验日志.md)。无需每次扫描全仓库或通读旧日志。
3. 历史原文与移出的教学 / 故障排查材料在[归档索引](docs/archive/20261119/index.md)；固定论文结果在[六模型报告](docs/reports/lpi-six-models-20261013/README.md)。

开始先做只读检查：

```bash
git status --short --branch
python3 tools/validate_experiment_configs.py
python3 tools/summarize_experiments.py --check
python3 tools/migrate_historical_runs.py --verify
```

历史运行缺失时记录实际状态和缺失证据。保留用户已有未跟踪材料。

## 研究目标与当前进展

主线是**轻量化 DiffusionDet 用于 LPI 雷达时频信号检测**：以原生框空间扩散为对照，用标准预训练 RepViT / MobileNetV4、H128 窄 FPN / 动态头、六级参数共享降低体量。SAR 为前期筛选。

六模型均完成 200 epochs 与 best 统一 val/test，禁止原地重跑、恢复或延长。固定主批次为 `docs/reports/lpi-six-models-20261013/comparison.json`；旧四模型报告仅为 2026-09-28 截点，不能覆盖。

| ID | 模型 | 融合前参数 | 统一 test AP / % |
| --- | --- | ---: | ---: |
| lpi-000 | 原始 R50 | 110,557,686 | 92.4616 |
| lpi-001 | RepViT-M0.9 | 9,438,953 | 93.5208 |
| lpi-002 | MNV4-Conv-Small | 6,038,121 | 93.4801 |
| yolo-lpi-001 | YOLO26n | 2,505,750 | 89.6468 |
| yolo-lpi-002 | YOLO11n | 2,590,815 | 89.5376 |
| yolo-lpi-003 | YOLOv8n | 3,011,823 | 89.1073 |

原生 best val、final val、统一 best test 必须分开。R50 原生 best val AP 92.3150%（iter 379499）、final 91.8125%。LPI 参数为融合前 `model.parameters()`，含冻结参数、不含 buffers；SAR 历史 state_dict 全张量元素数和 trainable 参数另注明，不能混比。

f1 工作点六者背景均 `0/4950`，95% 单侧上限 `0.0006050153`；low_fa 的 R50 / YOLO26n 为 1 窗、YOLO11n 为 3 窗，其余 0。R50 / MNV4 low_fa 的目标级 `FP_obj` 为 95,806 / 21,706，不能与纯噪声观测窗 Pfa 混用；不能认证 `Pfa < 10⁻⁶`。

SAR：`sar-006` 为固定种子 / 固定 256 基线（best AP 67.7707%）；`sar-007`～`014` 为筛选；正式 `sar-015` RepViT / `016` MNV4 best AP 67.8786% / 67.2254%，均单种子且禁止原地重跑。`sar-002` invalid；`yolo-sar-001/002/003` 仍 planned。全部历史限制查索引，不以新规则追溯修改旧运行。

框空间 Flow Matching 通过 `MODEL.DiffusionDet.TRANSPORT` 选择。`lpi-test-015` 已通过 500 框单步留出确认。末期权重对比 `flow-test-001` 和 `ddim-test-001` 中，Flow 通过共同 loss 判据，全量 val AP 为 93.286% / 93.314%（Flow / DDIM）。 [末期权重对比](docs/FlowDet对比实验.md#结果)

正式全量 `lpi-003` 完成 200 epochs（330,000 步）。其原生 best val AP 为 92.5924%，best 统一 test AP 为 92.7986%，分别比 `lpi-002` 低 0.8182 和 0.6815 个百分点。f1 背景虚警窗均为 `0/4950`，low_fa 为 Flow `13/4950`、DDIM `0/4950`。正式对照单独报告，六模型主批次锁定于 2026-10-13。 [全量 Flow 对照](docs/FlowDet对比实验.md#全量-flow-正式实验) · [实验索引](summary.json)

下一正式 ID 候选为 `lpi-005`、`yolo-lpi-004`、`sar-017`、`yolo-sar-004`。测试 ID 使用前复查配置、索引、运行目录和缓存。

## 模块职责与数据流

```text
dataser_process/generate_lpi_dataset.py
  → lpi_sim/{planning,signals,time_frequency,generation,validation,workflow}
  → LPI_COCO：图像 / COCO与YOLO标签 / 场景元数据 / 冻结清单

train_lpi.sh → lpi_train.py：环境、配置、数据、显存、状态预检与源码快照
  → Difdet：lpi_diffusion_train.py → train_net.Trainer
      → datasets.py → dataset_mapper.py → backbone / FPN
      → detector.py（加噪 / 插值与采样）→ head.py（动态头）→ loss.py
  → yolo：lpi_yolo.LpiDetectionTrainer（保留空标注、固定输入与Batch）
  → best / latest、冻结配置、初始化指纹、训练清单 / 源码快照

evaluate_lpi.sh → lpi_evaluate.py
  → lpi_predict.py：固定逐图输入、顺序与随机种子，导出完整预测
  → lpi_metrics.py：val冻结f1/low_fa → test按SNR/类别与背景窗统计
  → 时间戳评价目录 → summarize_experiments.py → 根summary.json
```

| 入口 / 模块 | 职责 |
| --- | --- |
| `train_net.py` / `experiment_manager.py` | DiffusionDet 训练 / 原生评价，目录与清单生命周期保护 |
| `diffusiondet/detector.py` / `head.py` / `loss.py` | 选定的框传输、动态头、匹配与损失 |
| `diffusiondet/timm_backbone.py` / `mobilenetv4.py` | 标准 timm / 本地轻骨干适配 |
| `detectron2/modeling/backbone/{resnet,fpn}.py` | ResNet 与 FPN |
| `diffusiondet/dataset_mapper.py` / `datasets.py` | 映射增强，集中注册 LPI / SAR |
| `configs/experiments/lpi/` / `configs/yolo/lpi/` | 当前六模型与新增独立实验配置 |
| `tools/new_lpi_experiment.py` / `lpi_common.py` | 新 ID 克隆、动态发现、跨环境执行、身份与数据校验 |
| `tools/lpi_train.py` / `lpi_yolo.py` | LPI 两框架预检及训练适配 |
| `tools/lpi_predict.py` / `lpi_metrics.py` | 可追溯完整预测、统一指标与置信上限 |
| `tools/smoke_lpi.py` / `profile_lpi_batch.py` | 独立测试 ID 的链路 / 容量验证 |
| `tools/screen_lpi_flow.py` | 场景冻结、传输方式配对短训与留出确认 |
| `tools/compare_lpi_transports.py` | 两种框传输的末期权重配对对比与全量 val |
| `demo.py` | 单图 / 目录可视化与 JSON；完整权重、固定 seed、输出保护 |
| `tools/summarize_experiments.py` | 增量统一索引、只读检查、显式文档表格刷新 |
| `tools/report_lpi_results.py` | 固定主批次的论文汇总 / 图表，不默认改选最新评价 |
| `tools/prepare_sar_yolo_dataset.py` / `evaluate_yolo_coco.py` | 历史 SAR 标签桥接与统一 COCOeval |
| `docs/` / `runs/` | 人工文档与报告资源 / 本地运行证据和权重 |

上游 COCO / LVIS 配置留在 configs 根目录，不批量改写。禁止在源码中按实验 ID 写模型条件分支；新行为用语义明确的配置开关并保持默认行为。

## 环境与数据

不要假设 shell 已激活训练环境。便携入口优先接受 `DIFFUSIONDET_PYTHON` / `YOLO_PYTHON`，否则解析相应 Conda 环境；不写死本机绝对路径。

| 环境 | 固定关键版本 | 本机 Python（仅供定位） |
| --- | --- | --- |
| Difdet | torch 2.10.0+cu128 / torchvision 0.25.0+cu128 / timm 1.0.24 | `/home/troy/anaconda3/envs/Difdet/bin/python` |
| yolo | torch 2.9.1+cu128 / torchvision 0.24.1+cu128 / ultralytics 8.4.91 | `/home/troy/anaconda3/envs/yolo/bin/python` |

Difdet 使用本仓库 Detectron2 CPU-only `_C`；普通 ROIAlign / NMS 走 TorchVision CUDA。YOLO 环境不用于导入本仓库 Detectron2。安装、扩展构建和两环境导入命令以 README 为准，训练前必须验证 CUDA / 导入路径；生成器和统一指标使用 Difdet。

LPI 固定 `LPI_COCO/`，99,000 图 / 237,600 框，五类、11 档 SNR（−10～10 dB，步长 2）、10% 纯噪声，train / val / test = 39,600 / 9,900 / 49,500。场景先划分、再展开 SNR；纯噪声 `snr_db=null`，不得赋 SNR。COCO image_root 为仓库 `LPI_COCO`，file_name 自带 `images/<split>/`；类 ID 1～5，YOLO 为 0～4。注册 `lpi_train/val/test`，保留空标注。

历史数据 `SAR_COCO_ship` 为 31,783 / 7,946 张单类 ship。SAR YOLO 用硬链接，不能用会破坏 Ultralytics `/images/` 语义的目录软链接；不改原 COCO JSON。数据和权重不提交 Git。

LPI 固定 640、无增强、通用预训练、FP32。六模型主批次种子为 `40244023`，`lpi-003` 冻结配置的种子为 `1`，运行目录沿用 `seed40244023` 后缀。Batch 为 R50 / RepViT / MNV4 / YOLO26 / 11 / v8 = 12 / 16 / 24 / 72 / 80 / 96，可用显存预检下限 20 GiB。OOM 不自动降 Batch，不得绕过 LPI 适配用通用 YOLO 入口。

## 实验与证据保护

- 运行目录 `runs/<DATASET>/<ID>__<NAME>/`；YOLO 为 `runs/yolo/<DATASET>/...`。已占用 ID 永不复用，创建时检查配置 / 索引 / 目录。smoke 不进正式排名。
- 普通训练发现非空规范目录则退出且不改写；未完成实验显式 resume，检查 latest、last_checkpoint、配置、数据、状态。已完成实验不可恢复 / 延长。eval-only 与 resume 互斥。
- 训练固定非负 seed；每个 STEPS 小于 MAX_ITER。更改 Batch 时同步记录 LR / 迭代 / warmup / milestones，已启动实验需新 ID。
- 评价显式指定 best / latest / final 模型权重；预测列表永远不是模型权重。best 用于主评价；last_checkpoint 保持指向 latest 用于续训。评价输出为 UTC 时间戳子目录。
- R50 现存目录有 `_orgin` 后缀。历史评价显式 `--run-dir` 并校验身份 / 冻结配置；不重命名旧目录、不创建兼容软链接。
- 历史 config、log、metrics、权重、预测与指纹均不可追溯改写。注释也改变实现指纹；旧报告只证明当时内部一致性，不将旧预测改标为当前源码。
- 生成器 resume 与评价 reuse 继续严格核验实现指纹；训练恢复核验配置 / 数据 / 状态 / checkpoint 并追加源码快照。初始化指纹仅首次预训练成功加载后写入，恢复不覆盖、不补造。
- SAR 正式训练先提交再逐个启动。LPI 允许先验证训练再提交，保存未提交源码快照。正式实验逐个启动。
- 单项训练或连续训练组合预计超过 2 小时，由 AI 完成配置、脚本、预检和启动说明，交由用户启动。当轮用户明确指令可授权启动指定实验。
- 新建实验 YAML 直接列出身份、模型与初始化、数据、训练预算、学习率、采样、验证、保存及早停的关键参数，并为可调值添加中文注释。新建测试 YAML 放在 `configs/experiments/test/`，文件名和 `EXPERIMENT.ID` 一致，使用 `<前缀>-test-<三位编号>`。
- summary 增量保留缺失历史；状态与文件可用性分开，未知为 null 并注明原因；新评价不自动替换固定六模型主批次。自动汇总失败只报告，不能改变训练完成状态。

## 验证与维护

普通文档修改做链接、数值和 diff 检查；入口 / 索引变更需保护行为测试。涉及模型执行时按导入 → 构建 / shape / 权重 → 独立测试 ID 短训练 → 正式实验递进，本次文档整理不启动正式训练。

```bash
conda activate Difdet
export PYTHONNOUSERSITE=1
python -m unittest discover -s tests -p 'test_*.py' -v
python -m unittest discover -s dataser_process/tests -p 'test_*.py' -v
python tools/validate_experiment_configs.py
python tools/summarize_experiments.py --check
python tools/prepare_sar_yolo_dataset.py --check-only
python tools/migrate_historical_runs.py --verify
python tools/check_project_docs.py
git diff --check
```

代码可读性重构须保留公开签名、配置键、注册名、state_dict 键 / shape、参数共享、随机调用和算子次序；先保存改前源码，再用 `tools/verify_readability_refactor.py` 在临时目录比较输出、损失、梯度、一次优化更新、RNG 与仿真图像 / 标签，不等价则撤回。

完成实验或修正关键事实后刷新 summary，并更新实验日志的一条简短维护记录；影响上手时同步 README，影响数据或研究结论时更新对应段落。`--update-docs` 只改 README / 日志的标记表格，人工结论由事实审核后维护。

## 后续 AI 必须遵守的文档要求

> 除面向 AI 的上下文文档和实验日志外，所有面向人的项目文档必须简洁明了、重点突出，让读者快速了解实验内容、当前进展和关键结论。避免重复叙述、无关细节和结果堆砌；详细配置、完整指标与溯源证据通过链接查阅。新增内容应整合、替换已有表述，避免持续追加造成冗杂。

实验日志可以详尽，但总览必须清楚、条目统一、证据可定位。README 负责使用，实验日志负责事实，分析文档负责问题—方案—证据—局限，数据说明负责定义；阶段章节只作导航，不重复逐项记录。维护改动用“日期＋一句话概括＋必要链接”。规范已持久化于实验日志第 6.1 节，后续 AI 同样执行。
