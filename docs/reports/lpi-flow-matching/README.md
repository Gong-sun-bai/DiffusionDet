# LPI 框空间 Flow Matching 短训分析

2026-11-29。**10% 的 \(t=0\) 混采配方通过短训留出确认。** 以同一 MNV4 模型、500 个候选框和一次六级检测头调用比较，留出 AP 提高 6.91 个百分点，−10 和 −8 dB 的 Pd 均提高。后续正式复核的配置为 `lpi-004`。 [留出报告](../../../runs/lpi/lpi-test-015__mnv4-flow-pilot-time-zero/evaluations/20261128T165839.077765Z/flow_pilot.json) · [正式配置](../../../configs/experiments/lpi/lpi-004.yaml)

## 改动与验证

训练从标准高斯源框 \(z\) 与目标端点 \(x_1\) 构造 \(x_t=(1-t)z+tx_1\)。沿用六级动态头的端点检测监督。推理从 \(t=0\) 出发，以当前框状态和预测端点做 Euler 更新，末步直接使用该次头调用的预测框和分类分数。旧 DDIM 的逐字节回归、Euler 数值算例和两组 GPU 冒烟已通过。两组均为 6,038,121 参数，骨干、FPN、匹配和检测集合损失相同。 [实现](../../../diffusiondet/detector.py) · [机制测试](../../../tests/test_flow_matching.py) · [实验日志](../../实验日志.md#4-方法论改进实验)

两组同初始化、同一 train 子集及 1,320 iter。训练 2,640 图，调参与留出各 660 图，保留信号场景全部 11 档 SNR，两个 val 子集场景互斥。短训及评价累计约 1 小时 43 分钟。

| 调参集，500 框单步 | AP | ΔAP | ΔPd，−10 dB | 判定 |
| --- | ---: | ---: | ---: | --- |
| DDIM | 50.16% | — | — | 对照 |
| 线性 Flow | 52.85% | +2.69 点 | −2.08 点 | 超过允许的 2 点 Pd 降幅 |
| Flow 加 10% \(t=0\) 混采 | 54.94% | +4.79 点 | −0.69 点 | 通过 |

混采增加纯高斯起点的训练覆盖，对应单步推理输入。混采变体的两步和三步 AP 分别为 54.50% 和 52.47%，P95 为 37.63 和 52.21 ms。128 框单步降至 19.17 ms，AP 为 48.96%。筛选保留 500 框单步。 [首版调参](../../../runs/lpi/lpi-test-014__mnv4-flow-pilot-flow/evaluations/20261128T161823.480869Z/flow_pilot.json) · [混采调参](../../../runs/lpi/lpi-test-015__mnv4-flow-pilot-time-zero/evaluations/20261128T165545.351636Z/flow_pilot.json)

## 锁定配方后的留出确认

| 指标 | DDIM | Flow 混采 | 差值 |
| --- | ---: | ---: | ---: |
| COCO AP | 50.29% | **57.20%** | +6.91 点 |
| AP75 | 55.78% | **62.55%** | +6.76 点 |
| F1 工作点 Pd，−10 dB | 65.97% | **77.08%** | +11.11 点 |
| F1 工作点 Pd，−8 dB | 70.14% | **77.78%** | +7.64 点 |
| 模型 P95 | 22.26 ms | 21.76 ms | −0.50 ms |
| F1 工作点背景虚警窗 | 0/66 | 0/66 | 0 |
| low_fa 工作点背景虚警窗 | 0/66 | 1/66 | +1 |

500 次配对场景 bootstrap 的 ΔAP 95% 区间为 **+3.56 至 +10.34 点**。F1 工作点下，目标级 `FP_obj` 从 578 降至 440；low_fa 下则从 1,644 增至 6,500，Precision 从 46.01% 降至 19.12%，即使 Pd 从 88.45% 升至 97.03%。正式复核应同时报告 Pd、Precision、F1、`FP_obj` 与背景窗虚警。0/66 和 1/66 窗的单侧 95% 上限分别为 4.44% 和 6.99%。该结论限于单种子短训和验证留出图，正式统一 test AP 仍待测量。 [完整指标、阈值与计时](../../../runs/lpi/lpi-test-015__mnv4-flow-pilot-time-zero/evaluations/20261128T165839.077765Z/flow_pilot.json)

## 正式训练指令

`lpi-003` 已按要求中止，最后一条训练记录为零基 `iter=742`，尚未产生可恢复权重或正式评价。其运行目录保留。新配置 `lpi-004` 沿用同一配方，从通用预训练独立起跑，640 FP32、Batch 24、seed `40244023`，200 epochs 共 330,000 iter。 [中止清单](../../../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-ep200-seed40244023/experiment_manifest.json) · [新配置](../../../configs/experiments/lpi/lpi-004.yaml)

决定启动正式实验时，在仓库根目录依次运行：

```bash
bash tools/train_lpi.sh lpi-004 --check-only
bash tools/train_lpi.sh lpi-004
# 训练完成且 model_best.pth 存在后执行统一评价
bash tools/evaluate_lpi.sh lpi-004
```

正式评价用 best 在完整 val 冻结两个工作点，再在完整 test 与固定 `lpi-002` 对照。预登记目标为 test AP 至少 **93.9801%**，同时检查 AP75 至多下降 1 点、两档低 SNR Pd 各至多下降 2 点、两个工作点背景虚警各至多增加 1 窗，以及同设备配对计时的 P95 至多增加 5%。 [固定对照](../lpi-six-models-20261013/comparison.json)
