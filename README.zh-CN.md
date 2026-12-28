# LoGRef

LoGRef（Longitudinal Geometry Refinement）用当前激光雷达扫描和同车历史观测修正跟踪框的纵向几何。跟踪器互换前后端标签时，历史翻转票要变号才能继续支持原来的端点。回波沿车轴的投影跨度保持不变，可以为延长偏短的车框提供证据。输出保留原中心、宽度、高度及轨迹编号。

[中文论文](paper/LoGRef-zh.pdf) · [英文论文](paper/LoGRef-en.pdf) · [LaTeX 及入稿图表](paper/LoGRef-LaTeX.zip)

在 URScenes mini 上，LoGRef 使 AB3DMOT 和 SimpleTrack 的车身两端平均定位误差分别降低 65.2% 和 65.6%。两套跟踪器共用同一批录制。评价对象为宽体车 Wide_body_vehicle，对应标注 vehicle.construction 和检测类别 construction_vehicle，未纳入单列的 Mine_truck 类别。对于输入偏短的框，沿修正后的纵轴恢复车长让端点误差再降低约 20 厘米。[配对数据与核对脚本](evaluation/derived/LoGRef-data.zip)包含端点几何、上游阶段追溯、逐折校准、跟踪指标与时延记录。在相同校准预算下，加入回波跨度多修回 51 和 42 个短框，各新增 3 次越界。

AutoMine Mine-00 回放固定车长，只检验朝向与行驶方向的一致性。新增八个场景的 7,814 个矿卡标注车帧中，两套跟踪器分别匹配 530 和 513 个，最终可评 485 和 468 个。可评的输入轨迹中没有持续反向片段，修正后两套跟踪器与行驶方向相反的车帧均净增 7 个。在场景 03 原本方向一致的输入上，两套跟踪器各新增一段连续偏差，分别持续 5 帧和 3 帧。[评价协议与表 S6](evaluation/derived/)区分了新增场景和此前已评的两个场景，并给出各场景的覆盖率。

用 [README 中的四帧示例](README.md#run-a-short-sequence) 可以从空目录生成点云和输入框，再运行推理。最后一帧的输入框由 6 米延长到 8 米。示例用于确认安装与坐标接口，论文指标来自真实录制。

在仓库根目录运行以下命令，可从随包的逐观测数据重算主表，并核对论文精度下的数值。

```sh
python evaluation/evaluate.py --check --intervals
```

两套公开跟踪器使用相同的 23 个持续反向片段。完整方法和速度规则在每套上游上分别整段修回 18 个和 1 个。车长修正让两套上游分别有 4 个和 3 个原本在容差内的框越界，车队中位数或树模型对照各有 34 个。上述指标基于逐录制留出的预测。部署预设采用另存的固定参数，不能用开发数据上的部署回放替代这项评估。

[输入格式与推理](INFERENCE.md) · [训练与校准](training/README.md) · [指标口径](evaluation/README.md)
