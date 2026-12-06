# LoGRef

LoGRef（Longitudinal Geometry Refinement）用当前激光雷达扫描和同车历史观测修正跟踪框的纵向几何。跟踪器互换前后端标签时，历史翻转票要变号才能继续支持原来的端点。回波沿车轴的投影跨度保持不变，可以为延长偏短的车框提供证据。输出保留原中心、宽度、高度及轨迹编号。

[中文论文](paper/LoGRef-zh.pdf) · [英文论文](paper/LoGRef-en.pdf) · [LaTeX 及入稿图表](paper/LoGRef-LaTeX.zip)

用 [README 中的四帧示例](README.md#run-a-short-sequence) 可以从空目录生成点云和输入框，再运行推理。最后一帧的输入框由 6 米延长到 8 米。示例用于确认安装与坐标接口，论文指标来自真实录制。

在仓库根目录运行以下命令，可从随包的逐观测数据重算主表，并核对论文精度下的数值。

```sh
python evaluation/evaluate.py --check --intervals
```

两套公开跟踪器使用相同的 23 个持续反向片段。完整方法和速度规则在每套上游上分别整段修回 18 个和 1 个。车长修正让两套上游分别有 4 个和 3 个原本在容差内的框越界，车队中位数或树模型对照各有 34 个。上述指标基于逐录制留出的预测。部署预设采用另存的固定参数，不能用开发数据上的部署回放替代这项评估。

[输入格式与推理](INFERENCE.md) · [训练与校准](training/README.md) · [指标口径](evaluation/README.md)
