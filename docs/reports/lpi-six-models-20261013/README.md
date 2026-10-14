# LPI 六模型固定报告资源：2026-10-13

本目录只保存固定结果、生成表格和图表资源。研究过程、方法、分析和论文限定集中在[改进过程与实验结果分析](../../改进过程与实验结果分析.md)，当前状态及完整命令见[实验日志](../../实验日志.md)。[旧四模型资源](../lpi-four-models-20260928/README.md)仍保留为2026-09-28历史截点。

## 固定结果与生成方式

- [comparison.json](comparison.json)：六模型训练/评价来源、环境、源码快照、输入与预测哈希、阈值、原始计数及差值。
- [verification.json](verification.json)：重构对照、测试、六权重加载与静态检查范围；PANDA证据缺失单独记录。
- [metrics.csv](metrics.csv)：864行；六模型×12分组（总体及11档SNR）×6类别（all及五类）×2工作点。
- [tables.md](tables.md)：主表、训练、双工作点、背景、差值、全部SNR×类别表；百分数显示。

JSON/CSV的AP/Pd/Pfa/Precision/F1为0～1，delta_pp为百分点。参数统计在推理融合前，含冻结参数、不含buffers。日期固定，不自动改用新的评价批次。

```bash
# 在仓库根目录运行；默认只读取固定汇总。
PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python tools/report_lpi_results.py
# 从固定六次评价重新流式核验并汇总，仅写报告目录。
PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python tools/report_lpi_results.py --collect
# 选择独立输出目录。
PYTHONNOUSERSITE=1 /home/troy/anaconda3/envs/Difdet/bin/python tools/report_lpi_results.py --collect --output-dir /tmp/lpi-six-report
```

核验12份预测的356400条逐图记录、35429512个框：完整ID覆盖、预测/权重/配置/标注/数据清单哈希、阈值来源、背景次数与单侧95%上限、源码快照哈希和指标算术。AP与目标匹配计数沿用原报告，未独立重算匹配/COCOeval，未执行正式训练或推理。

历史implementation_sha256保留评价记录，与val/test及阈值/指标记录互相核对；不要求当前源码全文与旧评价相同，也不改标旧来源。当前输入文件须与记录一致；训练恢复的配置/数据/状态/checkpoint检查与逐次源码快照不变，预测--reuse继续严格核验实现指纹。原始产物位于被Git忽略的runs，分享证据时需单独交付。

## 图表

| 图 | PNG | PDF | 含义 |
| --- | --- | --- | --- |
| 参数量与AP | [PNG](parameters_ap.png) | [PDF](parameters_ap.pdf) | 六模型，参数对数轴，统一test AP |
| AP与SNR | [PNG](ap_snr.png) | [PDF](ap_snr.pdf) | 11档实测点；AP不套工作阈值 |
| Pd与SNR | [PNG](pd_snr.png) | [PDF](pd_snr.pdf) | f1/low_fa两工作点，阈值由val冻结 |
| 类别AP | [PNG](class_ap.png) | [PDF](class_ap.pdf) | 所有五类、六模型；零起点 |
| 背景Pfa | [PNG](background_pfa.png) | [PDF](background_pfa.pdf) | 每工作点4950窗；单侧95%上限；不认证10⁻⁶ |
| 训练验证 | [PNG](training_validation.png) | [PDF](training_validation.pdf) | 2×3分面，原生val诊断，不作为test排名 |

PNG为220dpi，PDF为矢量输出。SNR连线仅辅助阅读，不做插值门限推断或显著性声明。背景Pfa为零时保留零点，不替换任意小正数。
