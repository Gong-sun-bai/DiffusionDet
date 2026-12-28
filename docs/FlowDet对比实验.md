# LPI 框空间 Flow Matching 与 DDIM 对比

## 结果

2026-11-30，两组各完成 4 个 epoch 和 6,600 步，连同评估共用时 6 小时 8 分钟。主指标来自 9,900 张图的固定种子全量 val。工作点在 660 张图上校准，在场景互斥的其余 9,240 张图上评估。 [运行报告](../runs/lpi/flow-test-001__timm-mnv4-flow-t0mix-img640-bs24-warmstart-ep4-seed40244023/evaluations/20261129T222254.652545Z/report.md) · [完整指标](../runs/lpi/flow-test-001__timm-mnv4-flow-t0mix-img640-bs24-warmstart-ep4-seed40244023/evaluations/20261129T222254.652545Z/comparison.json)

| 末轮指标，500 框单步 | DDIM | Flow Matching |
| --- | ---: | ---: |
| 共同输入 loss | 0.9947 | 1.0287 |
| COCO AP / AP75 | 93.314% / 96.883% | 93.286% / 96.828% |
| F1 工作点 Pd，−10 / −8 dB | 99.06% / 99.50% | 98.66% / 99.06% |
| F1 工作点目标级错误框 / 背景虚警窗 | 456 / 0/924 | 206 / 0/924 |
| low_fa 工作点目标级错误框 / 背景虚警窗 | 36,840 / 42/924 | 21,761 / 18/924 |
| 模型 P95 | 26.48 ms | 26.64 ms |

- **热启动适应通过。** Flow 共同 loss 从第 2 轮的 1.0375 降至第 4 轮的 1.0287，较成熟权重起点 1.0199 高 0.87%，低于 1.1219 的验收上限。
- **AP 接近，虚警有改善。** Flow 的 AP 低 0.028 个百分点，未达到预设的 +0.5 点增益门槛。两档低 SNR Pd 分别低 0.40 和 0.45 点，低于允许的 2 点降幅。Flow 在各自校准的两个工作点下均减少了错误框，low_fa 的留出背景虚警率由 4.55% 降至 1.95%。
- 在 660 张诊断图上，Flow 增加到 2 或 3 步均降低 AP 并增加延迟。128 框单步较 500 框单步的 P95 低 3.01 ms，AP 低 0.11 点。这组结果反映成熟权重的迁移表现。 [独立全量训练](#全量-flow-正式实验)

## 实验协议

这组实验检验成熟 LPI 检测器切换框传输后的适应和检测变化。两个测试共用 `lpi-002` 的最终模型权重，重建 AdamW，从同一个参数和缓冲区状态起跑。Flow 分支去掉 12 个 DDIM 调度缓冲区，其余共享张量严格校验。 [Flow 配置](../configs/experiments/test/flow-test-001.yaml) · [DDIM 配置](../configs/experiments/test/ddim-test-001.yaml)

| 项目 | 设置 |
| --- | --- |
| 模型与数据 | MNV4/H128 六级共享头，完整 LPI train/val，640 FP32、Batch 24、固定种子 |
| 传输 | Flow 使用 10% `t=0` 混采及单步 Euler；DDIM 使用单步采样；两组均为 500 框 |
| 预算 | 每组 4 epochs / 6,600 步，第 2 轮末降 LR 至 `3.36e-7`，关闭早停 |
| 耗时 | RTX 2080 Ti 预计合计约 6 小时，预算 7 小时 |

在第 0、2、4 轮测量固定输入框和时间编码上的共同 loss，末轮以不高于起点的 110% 为接近判据。原生训练 loss 分开记录。比较第 2、4 轮的全量 val AP/AP75，并在等步数终点报告分 SNR／类别指标、虚警和延迟。额外比较多步与 128 框的成本。该实验的起点已适配扩散路径，结果用于判断成熟权重的迁移和适应。

## 迭代与验收

1. 线性框插值和 Euler 数值测试、DDIM 回归与 GPU 冒烟先确认实现，再用等预算短训筛选。首版线性 Flow 的 −10 dB 检出率下降超过 2 个百分点，加入 10% 的 `t=0` 样本后通过独立场景留出。 [短训证据](reports/lpi-flow-matching/README.md)
2. 若本次配对的末轮共同 loss 超过起点的 110%，先根据第 2、4 轮走势检查热启动适应速度，用新测试 ID 比较学习率或适应步数，每轮只改一个变量。若共同 loss 接近但 AP、低 SNR Pd 或虚警退化，单独验证 `t=0` 比例或推理步数。配方筛选参考既有门槛，相对 DDIM 的 AP 至少增加 0.5 个百分点、AP75 降幅至多 1 点、−10 和 −8 dB 的 Pd 降幅均至多 2 点、P95 延迟比至多 1.05。虚警同时看背景窗及目标级 `FP_obj`，新配方锁定后在此前未参与筛选的场景复核。
3. 留出确认通过后，`lpi-003` 从通用预训练权重独立训练，以 val AP 选 best，在 val 冻结两个工作点后与 `lpi-002` 比较。 [全量对照](#全量-flow-正式实验)

## 启动对比

在仓库根目录执行：

```bash
conda activate Difdet
python tools/compare_lpi_transports.py --check-only
python tools/compare_lpi_transports.py
```

两组运行目录位于 `runs/lpi/ddim-test-001__*` 和 `runs/lpi/flow-test-001__*`。汇总位于 Flow 运行目录的 `evaluations/<UTC>/report.md` 和 `comparison.json`，记录共同 loss、原生训练 loss、配对指标和用时。

若训练中断并已保存有效检查点，执行 `python tools/compare_lpi_transports.py --resume`。脚本会校验配置、数据及源权重指纹，并跳过已完成的训练臂。

## 全量 Flow 正式实验

**单步 Flow 的统一 test AP 为 92.7986%，较 DDIM 低 0.6815 个百分点。** 两组的 `f1` 背景窗均无虚警，Flow 在 `low_fa` 工作点出现 13 个背景虚警窗。

`lpi-003` 于 2026-12-05 完成 200 epochs（330,000 步），达到 `MAX_ITER`。两组均为 ImageNet 预训练 MNV4、H128 FPN、六级共享动态头，共 6,038,121 个参数，使用同一数据、640 FP32、Batch 24、500 框单步和相同 LR 调度。Flow 采用线性框插值、10% 的 `t=0` 混采和单步 Euler，启用的 loss 早停未触发。冻结种子为 `1`（Flow）与 `40244023`（DDIM），两次训练的初始化指纹和源码版本也不同。 [Flow 冻结配置](../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-full-ep200-seed40244023/config.yaml) · [DDIM 冻结配置](../runs/lpi/lpi-002__timm-mnv4-shared-img640-bs24-ep200-seed40244023/config.yaml)

| 训练与原生验证 | `lpi-002` DDIM | `lpi-003` Flow | Flow − DDIM |
| --- | ---: | ---: | ---: |
| best val AP | 93.4105% | 92.5924% | −0.8182 点 |
| best 权重 val AP75 | 96.9460% | 96.2343% | −0.7118 点 |
| best 所在轮次 | 180 | 170 | −10 |
| final val AP | 93.3672% | 92.4738% | −0.8934 点 |
| 训练日志平均每步 | 1.3601 s | 1.3786 s | +1.36% |

第 25 轮 Flow 高 1.0827 点，第 100 至 200 轮的 21 次同轮验证则均较低，平均相差 −0.6765 点。更早出现最佳轮次没有带来训练时间节省。原生 loss 由两条传输路径各自采样，收敛对照以验证 AP 为准。 [DDIM 原生指标](../runs/lpi/lpi-002__timm-mnv4-shared-img640-bs24-ep200-seed40244023/metrics.json) · [Flow 原生指标](../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-full-ep200-seed40244023/metrics.json) · [Flow 训练结果](../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-full-ep200-seed40244023/result_summary.json)

单步回归中，给定同一骨干和检测头参数、同一输入与随机种子，两条路径输出完全一致。正式对照反映两组训练获得的权重表现，种子差异限制了对传输机制的归因。 [单步回归测试](../tests/test_flow_matching.py)

### 统一 test 结果

两组均用原生 val 选出的 best 权重，在各自 9,900 张 val 图上冻结 `f1` 和 `low_fa` 工作点，再评估同一批 49,500 张 test 图的 118,800 个目标与 4,950 个纯噪声窗。推理均按固定评估种子 `40244023` 派生逐图随机种子，使用 640 输入、类别感知 NMS 0.5 和每图最多 100 个预测。DDIM 取原固定评价（协议 v1），Flow 取 2026-12-06 新评价（协议 v2），两批使用相同的匹配、阈值校准和指标定义。当前 DDIM 路径与历史预测在计时用的 230 张验证图上逐图完全匹配。 [DDIM 完整指标](../runs/lpi/lpi-002__timm-mnv4-shared-img640-bs24-ep200-seed40244023/evaluations/20260928T073309.460774Z/report/metrics.json) · [Flow 评价报告](../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-full-ep200-seed40244023/evaluations/20261206T075921.613946Z/report/report.md) · [Flow 完整指标](../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-full-ep200-seed40244023/evaluations/20261206T075921.613946Z/report/metrics.json)

| test 指标 | `lpi-002` DDIM | `lpi-003` Flow | Flow − DDIM |
| --- | ---: | ---: | ---: |
| COCO AP | 93.4801% | 92.7986% | −0.6815 点 |
| AP50 / AP75 | 98.9153% / 96.8331% | 99.0285% / 96.5311% | +0.1132 / −0.3020 点 |
| `f1` Pd / F1 | 98.7929% / 98.9082% | 98.7736% / 98.7441% | −0.0194 / −0.1642 点 |
| `f1` Pd，−10 / −8 dB | 98.3056% / 98.6667% | 98.3333% / 98.5185% | +0.0278 / −0.1481 点 |
| `f1` Precision / `FP_obj` | 99.0238% / 1,157 | 98.7146% / 1,528 | −0.3092 点 / +371 框 |
| `low_fa` Pd / Precision | 99.6229% / 84.5021% | 99.1625% / 97.8041% | −0.4604 / +13.3019 点 |
| `low_fa` `FP_obj` | 21,706 | 2,645 | −19,061 框 |
| 背景虚警窗，`f1` / `low_fa` | 0/4,950 / 0/4,950 | 0/4,950 / 13/4,950 | 0 / +13 窗 |

- **检测精度。** Flow 的 AP50 小幅提高，AP75 和总体 AP 下降。11 档 SNR 的 AP 均较低，降幅为 0.61～0.80 点。五类中 BPSK 降幅最大，从 86.94% 降到 85.19%。两档最低 SNR 的 `f1` Pd 变化在 0.15 点以内。
- **工作点取舍。** `f1` 下 Flow 多出 371 个目标级错误框，两组背景均为 0/4,950。各自使用 val 冻结的 `low_fa` 阈值（DDIM 0.00906，Flow 0.05821）时，Flow 的 Precision 更高、Pd 更低，并多出 13 个纯噪声虚警窗。该工作点的背景 Pfa 为 0.2626%，单侧 95% 上限为 0.4172%。0/4,950 时对应上限为 0.06050%，两组均无法认证 `Pfa < 10⁻⁶`。
- **单图延迟。** RTX 2080 Ti、Batch 1，按 DDIM → Flow → Flow → DDIM 顺序计时。每次用同一批图预热 30 张、测量 200 张的 CUDA 模型调用。两次 P95 范围分别为 DDIM 22.02～22.42 ms、Flow 22.15～22.51 ms，本机未观察到稳定的 P95 下降。 [配对计时与预测抽核](../runs/lpi/lpi-003__timm-mnv4-flow-t0mix-img640-bs24-full-ep200-seed40244023/evaluations/20261206T075921.613946Z/paired_latency.json)
- **配方评价。** 当前配方未达到预设的 +0.5 点 AP 增益。受控短训的早期增益和成熟权重热启动的虚警改善均未在独立全量训练中复现。正式结果对比限于两次单种子训练，Flow 机制的单独贡献需在共同种子和初始化下检验。
