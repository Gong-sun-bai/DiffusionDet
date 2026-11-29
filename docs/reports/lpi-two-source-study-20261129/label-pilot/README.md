# 8 张实测图的转换与试标示例

这是预测前固定的 AI 辅助试标，尚需领域人员独立复核。来自四个事件的八种视图，不能当成八个独立场景。结果与解释见[简明报告](../README.md)。

- [images](images/)：八张完整的 640×640 模型输入图，1546 两通道各一张，PA 0°、PA 30°、SF 各有 100/20 μs 两种视图。
- [labelme](labelme/)：八份可打开修改的矩形标注。`LFM` 为已知类；`unknown_SF` 只表示未知波形轮廓，不是项目第六类。
- [instances_lfm_trial.json](instances_lfm_trial.json)：六张 LFM 图、六个框，COCO `bbox=[x,y,width,height]`，LFM 类别编号为 1。
- [labels_lfm](labels_lfm/)：同六个框的 YOLO 文本，LFM 类别编号为 0，后四列为归一化中心坐标及宽高；是格式示例，尚未组织成训练集。
- [unknown_controls.json](unknown_controls.json)：SF 两张图单独管理，不能因没有已知类标签而当作纯背景。
- [samples.json](samples.json)：每张图对应的原始文件、片段位置、通道、时窗和试标物理边界。
- [matching-results.csv](matching-results.csv)：每张图的预测类别、分数、框匹配和漏检情况；[完整预测](matching-results.json)保留所有模型输出。

若使用 LabelMe，打开 `labelme` 内的 JSON 即可读到对应图像。复核时先隐藏模型结果，根据波形、采集资料和统一边界规则审核，再保存标签。复核后应生成新的结果版本，避免覆盖本次试标对照。

两张说明图：[信号转换](conversion-explained.png)说明时间、频率和成图尺度；[试标与预测对照](label-vs-prediction.png)用绿色、橙色分别表示试标框和模型框，显示匹配、漏检和误分类。

本轮实现脚本保存在[本地分析目录](../../../../runs/analysis/lpi-label-pilot-20261129T114740Z/)，原始硬盘只读，未训练模型。
