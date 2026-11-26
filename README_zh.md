[English](README.md) | [简体中文](README_zh.md)

<div align="center">

# The Last Remote Sensing Model Built by Humans?<br>Casting *Any* Earth Observation Task as Recursive Self-Improvement

**[Sijie Zhao](https://scholar.google.com/citations?user=o-GZavgAAAAJ&hl=en)**<sup>1,2\*</sup> &nbsp;
**[Zeqi Zhou](https://scholar.google.com/citations?user=_fZaSDkAAAAJ)**<sup>1,2\*</sup> &nbsp;
**[Heli Qi](https://scholar.google.com/citations?user=CH-rTXsAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**[Xuanchao Fu](https://scholar.google.com/citations?user=D0IIjfUAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**[Zhuo Zheng](https://scholar.google.com/citations?user=CREpn_AAAAAJ&hl=en)**<sup>3</sup> &nbsp;
**[Junshi Xia](https://scholar.google.com/citations?user=n1aKdTkAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**[Junjue Wang](https://scholar.google.com/citations?user=H58gKSAAAAAJ&hl=en)**<sup>1,2</sup><br>
**[Weihao Xuan](https://scholar.google.com/citations?user=7e0W-2AAAAJ&hl=en)**<sup>1,2†</sup> &nbsp;
**[Naoto Yokoya](https://scholar.google.com/citations?user=DJ2KOn8AAAAJ&hl=en)**<sup>1,2†</sup>

<sup>1</sup>东京大学 &nbsp; <sup>2</sup>理化学研究所（RIKEN） &nbsp; <sup>3</sup>斯坦福大学

<sup>\*</sup>共同第一作者 &nbsp; <sup>†</sup>通讯作者

[![arXiv](https://img.shields.io/badge/arXiv-2610.18845-b31b1b.svg)](https://arxiv.org/abs/2610.18845)
![Status](https://img.shields.io/badge/status-ongoing-orange.svg)
[![Models](https://img.shields.io/badge/models-Hugging%20Face-yellow.svg)](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)
[![Code](https://img.shields.io/badge/training%20code-available-brightgreen.svg)](train)
[![License](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)

</div>

> [!NOTE]
> **论文中的 16 个模型已发布，并附有在单张 GPU 上从零训练每个模型的代码（两个 LRS-GRO 管线不需要训练）。** 见[模型](#模型)一节。
> 本项目仍在进行中：我们正把实验扩展到更多的遥感任务和智能体，结果会更新到论文中。

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="RSI4EO overview">
</p>

<p align="center"><em>
RSI4EO 把任何遥感任务表述为一个 harness 和一个 verifier：harness 规定智能体可以用什么，verifier 规定什么算成功。(a) 通用的编程智能体自己编写并训练遥感模型，只能拿到封闭的 verifier 返回的分数。(b) 每一代模型都由上一代的输出训练而来，由 verifier 决定保留哪一代。得到的模型在全部 10 个任务上都超过了此前的最好水平。
</em></p>

## 动态

- **2026-11-26**：在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO) 上发布主结果中的 16 个模型及其推理代码，并发布从零训练每个模型的代码（[`train/`](train)）；两个 LRS-GRO 管线不需要训练。
- **2026-10-13**：论文第一版已上线 [arXiv](https://arxiv.org/abs/2610.18845)。

## 亮点

遥感（EO）模型至今仍靠人手工打造：每遇到一个新任务，都要由专家设计训练方案，再对着基准反复调优。我们表明，这个循环可以交给智能体来完成。

- **构建遥感模型的新范式。** 任何可以验证的任务都可以写成一个 **harness**（规定智能体可以用什么）和一个 **verifier**（规定什么算成功）。遥感中丰富的验证来源（有标注的基准、独立的传感器、物理模型、对同一地点的重复观测）都成为智能体直接优化的目标，各种学习设定也都变成了对这两个组件的不同选择。
- **开放的遥感任务集。** 我们把论文中的任务以 harness 和 verifier 成对的形式发布，任何智能体都可以在离线的 [Harbor](https://github.com/harbor-framework/harbor) 容器中运行。任务覆盖光学、SAR、光学–SAR 和多光谱时间序列影像以及自然语言问题，输出包括像素级、实例级、连续值和文本，其中还有一个不允许训练的任务。
- **跨任务、跨标注量、跨智能体的证据。** 智能体构建的模型在全部 10 个任务上超过了此前的最好水平；在 LRS-GRO 上不训练任何参数，只用 114 个已作答的问题就做到了这一点。在 OpenEarthMap 上，工作风格不同的两个智能体都超过了此前的最好水平，其中一个只用了 11% 的标注。任务固定时，更强的智能体构建出更强的模型，因此遥感模型会随智能体一起进步。

## 工作原理

**任务 = harness + verifier。** 一个遥感任务是一对 *T = (H, V)*。

- **harness** *H* 给智能体的，正是遥感研究者起步时会有的东西：有标注的训练数据；任务提供时还有一批无标注数据；不带解码器和任务头的预训练编码器（在卫星影像上预训练的 DINOv3 ViT-L/16、DINOv2 ViT-L/14、ResNet-18 到 ResNet-101、EfficientNet-B0）；Python 深度学习和地理空间软件栈，以及 QGIS、SAGA 和 GDAL；还有一个刻意做得很朴素的起始管线（EfficientNet-B0 + FPN）。每个任务另外加入本领域的常用工具，例如 HRSID 的检测库、BRIGHT 的 Swin 和 VMamba 骨干网络。问答任务则只提供视觉语言模型 Qwen3-VL-8B。智能体在离线容器中有 4 张 GB200 GPU 和 12 小时，单次训练不得超过 4 小时。
- **verifier** *V* 是封闭的。它运行在存放验证数据的独立容器中，完全按最终评分的方式执行一条管线，只返回分数：任务指标，以及按类别、目标大小、高度区间或问题类型的细分，还有推理时间。智能体始终看不到验证集的影像和标注，但可以随时调用 verifier，次数不限。
- 智能体停止或预算用完时，它的最终管线在隐藏测试集上评测一次。管线中必须包含智能体自己训练的网络；不允许训练的任务除外，那里不得更新任何参数。

**递归改进。** 智能体用先前模型的输出训练出的每个模型称为一代。它的输出，例如在无标注数据上的伪标签和类别概率、检查点、交叉验证中的折外预测，都成为下一代的训练材料，由 verifier 决定保留哪一代。这种递归由智能体自己设计：任务说明允许这类方法，但不规定使用哪一种。在各次运行中，这些机制分别作用于数据层面（用伪标签做教师–学生训练）、参数层面（从先前的检查点出发或对其取平均）和预测层面（在智能体自己的预测上训练模型）。

**学习设定即 harness 和 verifier 的选择。** 少标注学习限制 harness 中的标注数据，免训练适配去掉其中可训练的参数，标注预算搜索寻找能达到目标分数的最小训练集，域适应则把 verifier 放在目标域上。智能体、verifier 的接口和最终评测都保持不变。

## 任务

10 个遥感任务，分属五类，传感器、输出和真值来源各不相同。每个基准都有一个全标注任务，其中 6 个另有少标注任务。基准名称链接到其原始论文。

| 基准 | 任务 | 输入 | 类别数 | 指标 | 训练 | Verifier | 测试 | 少标注任务 |
|---|---|---|---:|---|---:|---:|---:|---|
| [OpenEarthMap](https://openaccess.thecvf.com/content/WACV2023/html/Xia_OpenEarthMap_A_Benchmark_Dataset_for_Global_High-Resolution_Land_Cover_Mapping_WACV_2023_paper.html) | 土地覆盖制图 | RGB，0.25–0.5 m | 8 | mIoU | 2,700 | 300 | 500 | 6 个图块，每个大洲 1 个（0.2%） |
| [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) | 建筑损毁评估 | 光学 + SAR 影像对 | 4 | mIoU | 2,918 | 450 | 878 | 14 对，每个事件 1 对（0.5%） |
| [HRSID](https://doi.org/10.1109/ACCESS.2020.3005861) | 船舶实例分割 | SAR，0.5–3 m | 1 | mask AP | 3,090 | 552 | 1,962 | 36 张影像，来自 36 个场景（1.2%） |
| [PASTIS](https://doi.org/10.1109/ICCV48922.2021.00483) | 作物类型制图 | Sentinel-2 时间序列 | 19 | mIoU | 1,455 | 482 | 496 | 20 个序列，每个瓦片 5 个（1.4%） |
| [Open-Canopy](https://openaccess.thecvf.com/content/CVPR2025/html/Fogel_Open-Canopy_Towards_Very_High_Resolution_Forest_Monitoring_CVPR_2025_paper.html) | 冠层高度 | SPOT 6–7 RGB + 近红外，1.5 m | – | MAE (m) | 66,339 | 7,369 | 13,675 | 1,000 个图块，分布于法国全境（1.5%） |
| [WHU-Stereo](https://doi.org/10.1109/TGRS.2023.3245205) | 立体匹配 | 高分七号全色立体像对 | – | D1 (%) | 1,220 | 122 | 415 | – |
| [SEVIR](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html) | 降水临近预报 | 天气雷达 VIL，过去 65 分钟 | – | CSI-M | 35,718 | 9,060 | 12,159 | – |
| [LRS-GRO](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html) | 大幅影像问答，不允许训练 | RGB，最大 27,328 像素，+ 问题 | – | 准确率 | 2,656 | 855 | 9,734 | 114 个答案，每种问题类型 6 个（4.3%） |
| [LaSeRS](https://arxiv.org/abs/2512.20013) | 语言引导分割 | RGB + 自由文本查询 | 122 | gIoU | 23,939 | 1,600 | 1,158 | – |
| [CityNav](https://arxiv.org/abs/2406.14240) | 语言引导的无人机导航 | 正射影像、DSM、地标 + 文本 | – | SR (%) | 22,002 | 2,826 | 5,311 | – |

BRIGHT 和 PASTIS 把背景也算作一类。LRS-GRO、LaSeRS 和 CityNav 分别按问题、查询和回合计数。LRS-GRO 不允许任何训练，所以它的标注只用作示例和本地验证。Open-Canopy 和 WHU-Stereo 以机载 LiDAR 为准评分，SEVIR 以之后实际观测到的雷达帧为准，CityNav 则在训练中未出现的城区里闭环试飞每个策略来评分。在 OpenEarthMap 上还有两个标注预算任务：在冻结的 DINOv3 特征上用 k-center 无标注地对图块排序，分别取前 300 个和前 600 个。

## 模型

主结果中的 16 个模型（每个任务和标注设定各一个）连同推理代码放在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO) 上，在单张 GPU 上从零训练每个模型的代码在 [`train/`](train) 中；对两个免训练的 LRS-GRO 管线，那里的代码只负责组装管线。每个文件夹都有自己的 README，写明输入、训练步骤、单卡的用时和显存，以及运行命令。

| 任务 | 标注 | 指标 | 论文 | 发布的模型 | 差 | 单卡训练（GPU·h） | 权重和推理代码 | 训练代码 |
|---|---|---|---:|---:|---:|---:|---|---|
| OpenEarthMap | 少 | mIoU | 59.98 | 60.14 | +0.16 | 11.9 | [oem-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-few) | [`train/oem-few`](train/oem-few) |
| OpenEarthMap | 全 | mIoU | 71.58 | 71.73 | +0.15 | 5.1 | [oem-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-full) | [`train/oem-full`](train/oem-full) |
| BRIGHT | 少 | mIoU | 49.42 | 46.14 | −3.28 | 9.6 | [bright-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-few) | [`train/bright-few`](train/bright-few) |
| BRIGHT | 全 | mIoU | 71.56 | 71.59 | +0.03 | 19.9 | [bright-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-full) | [`train/bright-full`](train/bright-full) |
| HRSID | 少 | mask AP | 50.18 | 50.02 | −0.16 | 12.6 | [hrsid-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-few) | [`train/hrsid-few`](train/hrsid-few) |
| HRSID | 全 | mask AP | 68.68 | 68.51 | −0.17 | 14.9 | [hrsid-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) | [`train/hrsid-full`](train/hrsid-full) |
| PASTIS | 少 | mIoU | 50.13 | 49.25 | −0.88 | 13.5 | [pastis-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-few) | [`train/pastis-few`](train/pastis-few) |
| PASTIS | 全 | mIoU | 69.72 | 69.73 | +0.01 | 6.2 | [pastis-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-full) | [`train/pastis-full`](train/pastis-full) |
| Open-Canopy | 少 | MAE (m) ↓ | 2.723 | 2.722 | −0.001 | 10.4 | [ocanopy-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-few) | [`train/ocanopy-few`](train/ocanopy-few) |
| Open-Canopy | 全 | MAE (m) ↓ | 2.435 | 2.436 | +0.001 | 15.4 | [ocanopy-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-full) | [`train/ocanopy-full`](train/ocanopy-full) |
| WHU-Stereo | 全 | D1 (%) ↓ | 8.95 | 8.83 | −0.12 | 35.3 | [whustereo-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/whustereo-full) | [`train/whustereo-full`](train/whustereo-full) |
| SEVIR | 全 | CSI-M | 47.61 | 47.60 | −0.01 | 27.7 | [sevir-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/sevir-full) | [`train/sevir-full`](train/sevir-full) |
| LRS-GRO（不训练） | 少 | 准确率 | 65.76 | 65.76 | 0.00 | – | [lrsgro-few](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-few) | [`train/lrsgro-few`](train/lrsgro-few) |
| LRS-GRO（不训练） | 全 | 准确率 | 65.74 | 65.74 | 0.00 | – | [lrsgro-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-full) | [`train/lrsgro-full`](train/lrsgro-full) |
| LaSeRS | 全 | gIoU | 78.68 | 79.67 | +0.99 | 13.1 | [lasers-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lasers-full) | [`train/lasers-full`](train/lasers-full) |
| CityNav | 全 | SR (%) | 62.38 | 62.47 | +0.09 | 6.8 | [citynav-full](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/citynav-full) | [`train/citynav-full`](train/citynav-full) |

“论文”是论文中报告的那个模型在隐藏测试集上的分数，“发布的模型”是发布的权重的分数，“差”是发布的模型减去论文的分数，单位与指标相同。“单卡训练”是发布的模型在一张 NVIDIA GB200 GPU 上的训练总用时，取自各训练文件夹的 README；两个 LRS-GRO 管线不训练任何参数。

## 复现

除 LRS-GRO 两个免训练的管线外，每个发布的模型都用 `train/` 中的代码、在单张 GPU 上、以固定的随机种子从零重新训练；全部 16 个模型都由各自任务的评分程序在隐藏测试集上评分。发布的权重就是这次训练得到的权重，不是论文中那次运行的权重。16 个模型中有 15 个与论文相差不到 1 个点；两个 LRS-GRO 管线使用冻结的 Qwen3-VL-8B，分数与论文完全相同。唯一的例外是少标注的 BRIGHT：GPU 上的训练不能逐位确定，而它从 14 对有标注影像出发做 10 轮自训练，会把微小的数值差异放大，主要体现在建筑被分到三个损毁等级中的哪一级。

## 结果

### 一个智能体，10 个任务

下表是 Codex 搭配 GPT-6-Astra 在 4 张 GB200 GPU 上 12 小时内构建的模型在隐藏测试集上的分数，并与 harness 提供的起始管线、以及各基准标准协议下已发表的最好结果对比。Open-Canopy 的 MAE 和 WHU-Stereo 的 D1 越低越好。“–”表示没有该分数。

| 基准 | 指标 | 少标注<br>起始管线 | 少标注<br>RSI4EO | 全标注<br>起始管线 | 全标注<br>RSI4EO | 此前最好（SOTA） |
|---|---|---:|---:|---:|---:|---|
| OpenEarthMap | mIoU | 34.0 | **60.0** | – | **71.6** | 67.5 (PyramidMamba) |
| BRIGHT | mIoU | 37.3 | **49.4** | 61.8 | **71.6** | 68.9（集成） |
| HRSID | mask AP | 36.8 | **50.2** | – | **68.7** | 63.9 (LFG-Net, GCIE-Net) |
| PASTIS | mIoU | 14.0 | **50.1** | 53.0 | **69.7** | 67.1 (Exchanger + Mask2Former) |
| Open-Canopy | MAE (m) ↓ | – | **2.72** | 4.03 | **2.44** | 2.52 (PVTv2) |
| WHU-Stereo | D1 (%) ↓ | | | 25.61 | **8.95** | 10.00 (Meta-MRGE) |
| SEVIR | CSI-M | | | 38.52 | **47.61** | 45.21 (SimCast) |
| LRS-GRO（不训练） | 准确率 | 58.1 | **65.8** | 58.1 | **65.7** | 61.0 (GazeEarth) |
| LaSeRS | gIoU | | | 56.0 | **78.7** | 70.5 (FIRM-4B) |
| CityNav | SR (%) | | | 22.54 | **62.38** | 37.77 (GeoReasoner) |

在全标注下，相比此前的最好结果，CityNav 的成功率高 24.6 个点，LaSeRS 的 gIoU 高 8.2，HRSID 的 mask AP 高 4.8，LRS-GRO 的准确率高 4.7 个点，OpenEarthMap 的 mIoU 高 4.1，BRIGHT 高 2.7，PASTIS 高 2.6，SEVIR 的 CSI-M 高 2.4 个点，WHU-Stereo 的 D1 低 1.05 个点，Open-Canopy 的 MAE 低 0.08 m。空白格表示该任务没有少标注版本。在 LRS-GRO 上，智能体不训练任何参数，但它围绕冻结的 Qwen3-VL-8B 搭建的管线仍胜过所有已发表的方法，包括专门为大幅影像问答训练的模型。每次全标注运行花费 40 到 191 美元的模型调用费用，最多 48 GPU 小时；而专家手工开发需要数周到数月。

OpenEarthMap 报告的是官方验证集上 8 个类别的 mIoU：它的测试集标注不公开，所以用官方验证集作测试集。与已发表方法的完整对比见论文。

### 少量标注也能得到强模型

<p align="center">
  <img src="assets/labels.png" width="100%" alt="Few-label results on six benchmarks and the OpenEarthMap label budget">
</p>

<p align="center"><em>
(a) 各基准的少标注任务保留的训练标注比例（灰色），以及其分数占全标注分数的比例（蓝色）。(b) harness 中有 6、300、600 或全部 2,700 个有标注图块时，OpenEarthMap 隐藏测试集上的 mIoU。
</em></p>

在 LRS-GRO 上，只用 114 个已作答问题构建的管线与用全部 2,656 个答案构建的管线相当，并超过所有已发表的方法。在 OpenEarthMap 上，6 个有标注图块（0.2%）就得到 60.0 mIoU，高于在全部训练集上训练的 UNet（57.8）。在 Open-Canopy 上，1,000 个有标注图块（1.5%）的误差低于在全部 66,339 个图块上训练的 Scale-MAE、DeepLabv3 和 CLIP 预训练的 ViT-B。在 OpenEarthMap 上，只有 300 个图块（11%）、没有无标注数据时，Claude-Opus-5.5 已经超过全部 11 个已发表的方法（它们各用 2,500 到 3,000 个有标注图块训练）；从 600 个图块（22%）起，两个智能体都超过了。训练标注的大部分价值集中在最初的几百个图块上。

| 有标注图块 | 比例 | 无标注图块 | GPT-6-Astra | Claude-Opus-5.5 |
|---:|---:|---:|---:|---:|
| 6 | 0.2% | 4,194 | **60.0** | 56.7 |
| 300 | 11% | 0 | 64.3 | **67.8** |
| 600 | 22% | 0 | **69.4** | 68.6 |
| 2,700 | 100% | 1,500 | **71.6** | 70.8 |
| *此前最好，全部标注* | | | 67.5 | 67.5 |

### 更强的智能体构建更强的模型

5 个智能体在 6 个标注图块的 OpenEarthMap 上，使用相同的 harness、verifier 和 12 小时预算。Verifier 一列是每次运行中最好的 verifier 分数。

| 智能体 | 界面 | Verifier | 测试 mIoU |
|---|---|---:|---:|
| 起始管线 | – | – | 34.0 |
| Qwen3.8-27B | Claude Code | 40.8 | 39.5 |
| Qwen3.8-Max | Claude Code | 53.3 | 51.9 |
| Kimi-K3 | Claude Code | 57.3 | 55.5 |
| Claude-Opus-5.5 | Claude Code | 58.1 | 56.7 |
| GPT-6-Astra | Codex | 61.9 | **60.0** |

每个智能体都提升了起始管线，最多提高 26.0 mIoU。最强的四个各自独立地走到了同一套做法：预训练的 ViT-L 编码器配上自己设计的解码器、在无标注数据上自训练、多尺度测试时增强。由于只有智能体在变，遥感模型直接随构建它的智能体一起进步；智能体的每一次进步，都会在不增加人工开发的情况下变成更好的遥感模型。

最强的两个智能体工作风格不同。在 6 个图块的设定下，GPT-6-Astra 沿着一条很深的自训练谱系向 verifier 提交了 342 条管线，而 Claude-Opus-5.5 以更少、更大的步子提交了 43 条。6 个图块时 GPT-6-Astra 领先，300 个图块时 Claude-Opus-5.5 领先；从 600 个图块起，两者的分数相差不到一个点。

## 效果示例

发布的模型在测试样本上的预测。每张图用该基准的全标注模型（`<名字>-full`），OpenEarthMap 另外放了 6 个标注图块的模型（`oem-few`）。这些例子展示的是典型场景上预测得好的情况：在我们的模型单个样本分数排进前四分之一的测试样本中（HRSID、LaSeRS 和 LRS-GRO 是在随机抽取的一部分测试样本中），随机抽 10 个，再从中留下场景不同的 2 个。Open-Canopy 和 LRS-GRO 的例子是我们的模型比对比方法做得好的样本，所以这两张图不代表平均差距，平均差距见[结果表](#结果)。

**OpenEarthMap。** 达累斯萨拉姆密集的非正规住区和上海城郊带大棚农田的住区的土地覆盖，分别由用 6 个有标注图块训练的模型（`oem-few`）和全标注模型（`oem-full`）预测；只用 6 个图块时大棚有一部分被当成建筑，全标注模型能把它们分开。

<p align="center">
  <img src="assets/qualitative/oem.jpg" width="100%" alt="OpenEarthMap examples">
</p>

**BRIGHT。** 利比亚洪水和夏威夷山火之后建筑的损毁等级，由灾前光学影像和灾后 SAR 影像预测。

<p align="center">
  <img src="assets/qualitative/bright.jpg" width="100%" alt="BRIGHT examples">
</p>

**HRSID。** SAR 影像中的船舶实例：贴着码头停靠、和港口强散射混在一起的大船，以及散布在近岸水域的 9 艘小船。

<p align="center">
  <img src="assets/qualitative/hrsid.jpg" width="100%" alt="HRSID examples">
</p>

**PASTIS。** 由 Sentinel-2 时间序列得到的作物类型图，一个场景是作物种类多的大块规整地块，另一个是草场、高粱和油菜交错的不规则地块；最后一列标出分错的像素。

<p align="center">
  <img src="assets/qualitative/pastis.png" width="100%" alt="PASTIS examples">
</p>

**Open-Canopy。** 一片含高大林分的茂密林地和一片稀疏林地的冠层高度，旁边是已发表的 PVTv2 模型的预测（取自 Open-Canopy 作者官方公开的预测）；PVTv2 低估了高大林分，在稀疏林地上估高。

<p align="center">
  <img src="assets/qualitative/open-canopy.jpg" width="100%" alt="Open-Canopy examples">
</p>

**WHU-Stereo。** 由高分七号立体像对得到的视差：英德一处有树林和水田的村落，昆明一处高速公路旁的村落；最后一列标出误差超过 3 像素的像素。

<p align="center">
  <img src="assets/qualitative/whu-stereo.jpg" width="100%" alt="WHU-Stereo examples">
</p>

**SEVIR。** 提前 30 分钟和 60 分钟的天气雷达 VIL 预报，一个是带孤立强对流单体的带状雨带，另一个是形状不规则的块状风暴系统。

<p align="center">
  <img src="assets/qualitative/sevir.jpg" width="100%" alt="SEVIR examples">
</p>

**LRS-GRO。** 关于大幅影像中小目标的两道题，一道问冷却塔外表的颜色，一道问飞机是否在滑行；旁边是已发表的 GazeEarth 方法的答案，取自其官方公开的逐题预测。

<p align="center">
  <img src="assets/qualitative/lrs-gro.jpg" width="100%" alt="LRS-GRO examples">
</p>

**LaSeRS。** 按自由文本查询做分割：一条隐式查询，问两座冷却塔中哪座在排放蒸汽；一条查询同时要找港口里的货船和储罐。

<p align="center">
  <img src="assets/qualitative/lasers.jpg" width="100%" alt="LaSeRS examples">
</p>

**数据集和影像许可。** 图中的样本来自以下数据集，再使用时请引用原论文。

- OpenEarthMap（[Xia et al., WACV 2023](https://openaccess.thecvf.com/content/WACV2023/html/Xia_OpenEarthMap_A_Benchmark_Dataset_for_Global_High-Resolution_Land_Cover_Mapping_WACV_2023_paper.html)）：标注以 CC BY-NC-SA 4.0 发布；影像的许可按区域不同，见 [open-earth-map.org/attribution](https://open-earth-map.org/attribution.html)。图中只用了该页写明影像许可的区域。
- BRIGHT（[Chen et al., ESSD 2025](https://doi.org/10.5194/essd-17-6217-2025)）：CC BY 4.0（Zenodo 版）；光学影像来自 Maxar。
- HRSID（[Wei et al., IEEE Access 2020](https://doi.org/10.1109/ACCESS.2020.3005861)）：未写明许可。
- PASTIS（[Garnot and Landrieu, ICCV 2021](https://doi.org/10.1109/ICCV48922.2021.00483)）：CC BY 4.0；含经过处理的 Copernicus Sentinel 数据。
- Open-Canopy（[Fogel et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Fogel_Open-Canopy_Towards_Very_High_Resolution_Forest_Monitoring_CVPR_2025_paper.html)）：Etalab Open License 2.0；PVTv2 的预测取自 Open-Canopy 作者公开的版本。
- WHU-Stereo（[Li et al., IEEE TGRS 2023](https://doi.org/10.1109/TGRS.2023.3245205)）：未写明许可。
- SEVIR（[Veillette et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html)）：AWS 开放数据，使用不受限制。
- LRS-GRO（[Liu et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html)）：未写明许可；GazeEarth 的答案取自 GazeEarth（[Zhang et al., 2026](https://arxiv.org/abs/2609.31747)）公开的逐题预测。
- LaSeRS（[Xin et al., CVPR 2026](https://arxiv.org/abs/2512.20013)）：Apache-2.0；影像来自多个源数据集。

## 分析

**递归由智能体自己构建。** 在 6 个有标注图块的 OpenEarthMap 上，GPT-6-Astra 借助 verifier 选定编码器，用当前最好的模型给 4,194 个无标注图块打伪标签，然后进行了八代自训练，每一代都由 verifier 见过的最好管线来教。Verifier 分数每一代都在上升，从 56.7 升到 61.9 mIoU，远高于只用 6 个图块训练的最好模型的 53.0。在后几代中，智能体编写的控制脚本会根据 verifier 的记录挑选教师模型并自动启动下一代，于是递归从模型本身延伸到了改进模型的流程。BRIGHT、HRSID 和 Open-Canopy 的少标注运行也走到了类似的教师–学生循环，而任务说明并没有要求这样做。

<p align="center">
  <img src="assets/lineage.png" width="100%" alt="Lineage of the six-label OpenEarthMap run">
</p>

**大部分提升来得很早。** 在 GPT-6-Astra 于六个基准上的 14 次运行中，最终 verifier 提升的一半在中位数 0.8 小时后就已达到，90% 在 4.3 小时后达到。前期的步骤正是专家平时手工做的那些决定：借助 verifier 挑选预训练编码器、让训练方式匹配标注情况、调试、加入针对任务的结构。例如在 Open-Canopy 上，智能体发现默认的影像读取器把近红外波段当成了 alpha 通道，又推断出阴影的方向携带高度信息，因此训练时不做旋转和翻转。

**Verifier 分数能迁移到测试集。** 在 6 个标注图块的 OpenEarthMap 上，verifier 对 5 个智能体的模型给出的排序与隐藏测试集完全一致。在 OpenEarthMap 和 LRS-GRO 的每一次运行中，隐藏测试分数与 verifier 分数相差不超过 2.0 个点；在全标注 PASTIS 上不超过 0.2 个点，在 Open-Canopy 上不超过 0.07 m；在 HRSID 上测试分数甚至更高。

<p align="center">
  <img src="assets/runs.png" width="100%" alt="Progress within a run and verifier against hidden-test scores">
</p>

<p align="center"><em>
(a) GPT-6-Astra 的 14 次运行中，最终 verifier 提升随时间达到的比例。(b) 隐藏测试分数与最好 verifier 分数的对比；灰色带表示相差不超过 2 个点。
</em></p>

## 许可

- 本仓库和 Hugging Face 各文件夹中的**代码**：[MIT 许可](LICENSE)。
- Hugging Face 上的**模型权重**：[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。两个 OpenEarthMap 模型（`oem-few`、`oem-full`）沿用 OpenEarthMap 数据的许可，以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。两个 LRS-GRO 文件夹只有代码和配置。
- **DINOv3。** 有 11 个模型在推理时用到 DINOv3 ViT-L/16 SAT-493M（`bright-few`、`bright-full`、`citynav-full`、`hrsid-few`、`hrsid-full`、`lasers-full`、`ocanopy-few`、`ocanopy-full`、`oem-full`、`pastis-full`、`whustereo-full`），使用时还须遵守 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)，各自的文件夹中附有许可原文。
- 其他预训练模型（DINOv2、Qwen3-VL、SAM 2.1、ResNet 等）和数据集沿用各自的许可。数据集请从其原始来源获取。
- `assets/qualitative/` 中的**效果图**展示的是各基准数据集的样本，影像沿用[效果示例](#效果示例)一节列出的数据集许可。

## 引用

如果这项工作对你有帮助，请引用：

```bibtex
@article{zhao2026rsi4eo,
  title   = {The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement},
  author  = {Zhao, Sijie and Zhou, Zeqi and Qi, Heli and Fu, Xuanchao and Zheng, Zhuo and Xia, Junshi and Wang, Junjue and Xuan, Weihao and Yokoya, Naoto},
  journal = {arXiv preprint arXiv:2610.18845},
  year    = {2026}
}
```

## 联系

如有问题，请提交 [issue](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/issues) 或联系通讯作者。
