# LPI 四模型结果资源（2026-09-28）

> 本目录为2026-09-28四模型历史截点；当前六模型见[新报告](../lpi-six-models-20261013/README.md)。历史脚本只更新本目录资源，不写入当前六模型正文。

正文：[LPI 雷达信号检测实验分析与论文报告指南](../../改进过程与实验结果分析.md)。只包括 lpi-001、lpi-002、YOLO11n、YOLOv8n；不包括仍在训练的 YOLO26。

## 数据与可复现性

- [comparison.json](comparison.json)：四模型证据路径、训练完成状态及验证曲线、环境、参数量、权重/数据/预测哈希、阈值、全部分组指标、背景计数及模型间差值。审计结果为 `audit=passed`。
- [metrics.csv](metrics.csv)：576 行记录，含四模型×12组（整体及11个SNR）×6类条目（all及五类）×两个工作点。AP/Pd/Pfa 等概率口径为 0～1；Precision 由 TP/FP 派生。背景 Pfa 单独保存在 JSON，不能给纯噪声分配 SNR。
- [tables.md](tables.md)：全部主表、工作点计数、11档SNR和五类别，以及每模型 SNR×类别 AP/Pd 的完整可读表；百分数显示为0～100。
- [build_report.py](build_report.py)：CPU 汇总、只读证据核验与 Matplotlib 绘图脚本。不导入模型做推理、不调用训练、不重跑 COCOeval；仅输出报告文件。

在仓库根目录执行：

```bash
# 使用保存的汇总数据：不需要 runs/、数据集或权重，可重新生成图表
PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python docs/reports/lpi-four-models-20260928/build_report.py

# 需要本机原始产物：固定四个评价时间戳，重新核验后更新汇总
PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python docs/reports/lpi-four-models-20260928/build_report.py --collect
```

默认模式依赖 Python 与 Matplotlib/NumPy；`--collect` 另需仓库工具、PyYAML、SciPy 和原始产物。脚本使用路径定位仓库，不修改历史运行、冻结数据或配置。当前正文由tools/report_lpi_results.py显式更新；历史脚本不维护当前正文。更换数据或新的实验结论应另建带日期的报告，避免让本次结果静默漂移。

审计读取八份预测：每模型 val=9,900、test=49,500，合计237,600条逐图记录；比较预测哈希、图像ID集合、标注与数据清单、best权重、配置和实现指纹，重新统计验证/测试背景虚警及置信上限。核对阈值选择、报告 JSON/CSV、TP+FN/Pd/F1 算术、源码快照哈希和训练完成记录。目标匹配得到的 TP/FP/FN 与 COCO AP 沿用原评价报告，未独立重算；也未重复全量 PNG 重建校验。

参数量采用推理融合前 `model.parameters()` 计数，非 state dict 全张量计数。训练曲线保留各框架原生验证口径；test主表使用统一 COCOeval。单种子结果不含跨种子置信区间；背景误差线为单侧95%精确上限。

## 图表索引与图注

| 图 | PNG预览 | PDF导出 | 图注要点 |
| --- | --- | --- | --- |
| 参数量—AP | [PNG](parameters_ap.png) | [PDF](parameters_ap.pdf) | 五类实际模型，融合前参数；test AP；更多参数对应更高AP |
| AP—SNR | [PNG](ap_snr.png) | [PDF](ap_snr.pdf) | 11个实测档位；AP不使用工作阈值；分组只含对应信号图 |
| Pd—SNR | [PNG](pd_snr.png) | [PDF](pd_snr.pdf) | 左f1、右low_fa；各模型阈值在val冻结；Pd含正确分类和IoU≥0.5 |
| 五类别AP | [PNG](class_ap.png) | [PDF](class_ap.pdf) | 全部类别均展示；test总体分组；纵轴从零起 |
| 背景Pfa | [PNG](background_pfa.png) | [PDF](background_pfa.pdf) | 每模型每工作点4950窗；点为估计，上端为单侧95%上限；标注原始次数 |
| 训练验证曲线 | [PNG](training_validation.png) | [PDF](training_validation.pdf) | 各框架原生验证AP，分面展示；星号为best；不是统一test排名 |

图例用英文模型名便于论文排版，中文说明见正文。PNG为220 dpi，PDF为矢量导出。曲线连线只辅助阅读，不插值推断SNR性能；Pfa图线性轴能真实显示零计数，不将零值替换成任意小正数。

## 固定证据路径

以下目录均是本机被 Git 忽略的只读结果，分享文档时需要另行交付相应证据；轻量汇总及图表本身保存在本目录，可随文档分享。

- [lpi-001评价](../../../runs/lpi/lpi-001__repvit-m09-shared-img640-bs16-ep200-seed40244023/evaluations/20260928T063256.875998Z/report/metrics.json)
- [lpi-002评价](../../../runs/lpi/lpi-002__timm-mnv4-shared-img640-bs24-ep200-seed40244023/evaluations/20260928T073309.460774Z/report/metrics.json)
- [YOLO11n评价](../../../runs/yolo/lpi/yolo-lpi-002__yolo11n-pretrained-img640-bs80-ep200-seed40244023/evaluations/20260928T080857.251857Z/report/metrics.json)
- [YOLOv8n评价](../../../runs/yolo/lpi/yolo-lpi-003__yolov8n-pretrained-img640-bs96-ep200-seed40244023/evaluations/20260928T083352.306229Z/report/metrics.json)

数据清单SHA-256：`1865dd7f799e4535c9f6bb5f89c97b7ed10737b7c68360d522e27ec6a1efc932`。更细的指纹见 `comparison.json` 中每模型的 `bundles`、`source_snapshot` 和 `evidence_sha256`。
