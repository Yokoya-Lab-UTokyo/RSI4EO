[English](README.md) | [简体中文](README_zh.md)

<div align="center">

# The Last Remote Sensing Model Built by Humans?<br>Casting *Any* Earth Observation Task as Recursive Self-Improvement

**[Sijie Zhao](https://scholar.google.com/citations?user=o-GZavgAAAAJ&hl=en)**<sup>1\*</sup> &nbsp;
**[Zeqi Zhou](https://scholar.google.com/citations?user=_fZaSDkAAAAJ)**<sup>1\*</sup> &nbsp;
**[Heli Qi](https://scholar.google.com/citations?user=CH-rTXsAAAAJ&hl=en)**<sup>2</sup> &nbsp;
**Xuanchao Fu**<sup>2</sup> &nbsp;
**Minghao Liu**<sup>1</sup> &nbsp;
**[Zhuo Zheng](https://scholar.google.com/citations?user=CREpn_AAAAAJ&hl=en)**<sup>3</sup> &nbsp;
**[Junshi Xia](https://scholar.google.com/citations?user=n1aKdTkAAAAJ&hl=en)**<sup>2</sup><br>
**[Junjue Wang](https://scholar.google.com/citations?user=H58gKSAAAAAJ&hl=en)**<sup>1,2</sup> &nbsp;
**[Weihao Xuan](https://scholar.google.com/citations?user=7e0W-2AAAAAJ&hl=en)**<sup>1,2†</sup> &nbsp;
**[Naoto Yokoya](https://scholar.google.com/citations?user=DJ2KOn8AAAAJ&hl=en)**<sup>1,2†</sup>

<sup>1</sup>东京大学 &nbsp; <sup>2</sup>理化学研究所（RIKEN） &nbsp; <sup>3</sup>斯坦福大学

<sup>\*</sup>共同第一作者 &nbsp; <sup>†</sup>通讯作者

[![arXiv](https://img.shields.io/badge/arXiv-2610.18845-b31b1b.svg)](https://arxiv.org/abs/2610.18845)
[![Project page](https://img.shields.io/badge/project-page-1f6feb.svg)](https://yokoya-lab-utokyo.github.io/RSI4EO/)
[![Models](https://img.shields.io/badge/models-Hugging%20Face-yellow.svg)](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)
[![Tasks](https://img.shields.io/badge/tasks-16%20Harbor%20packages-blue.svg)](tasks)
[![License](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="RSI4EO 总览">
</p>

**RSI4EO 把任何遥感（EO）任务写成一个 harness 和一个封闭的 verifier：harness 规定智能体可以用什么（数据、预训练编码器、工具、算力），verifier 规定什么算成功，并且只返回分数。有了这两个组件，通用的编程智能体无需人工介入就能构建出遥感模型，并在自己的产出上递归地改进它。**

## 亮点

- 🏆 **5 类、10 个遥感任务全部超过此前最好水平**：对比的已发表方法超过 1,000 个，模型都由智能体在 12 小时内构建。
- 🏷️ **极少标注**：只用 0.2–4.3% 的训练标注，智能体构建的模型就达到了此前最好水平（使用全部标注）的 72–108%。
- 📈 **更强的智能体构建出更强的模型**：只用单张 GPU，智能体也在 10 个任务中的 8 个上超过此前最好水平；新一代智能体还在不断抬高分数，遥感模型会随智能体一起进步。
- 📦 **能用、能复现、能扩展**：16 个智能体构建的模型、在单张 GPU 上从零训练每个模型的代码、主结果背后的 16 个任务包，以及把自己的数据集做成任务的模板。

## 动态

- **2026-11-30**：论文更新版上线 [arXiv](https://arxiv.org/abs/2610.18845)，扩展到 10 个遥感任务。智能体构建的 16 个模型发布在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)，并附有在单张 GPU 上训练每个模型的代码（[`train/`](train)）和 16 个任务包（[`tasks/`](tasks)）。[项目主页](https://yokoya-lab-utokyo.github.io/RSI4EO/)直观展示了方法和结果。
- **2026-10-13**：论文第一版上线 arXiv。

## 目录

- [仓库里有什么](#仓库里有什么)
- [快速上手](#快速上手)
- [方法](#方法)
- [结果](#结果)
- [模型和任务](#模型和任务)
- [许可](#许可) · [引用](#引用)

## 仓库里有什么

| | 内容 | 位置 |
|---|---|---|
| 🤖 **模型** | 主结果中的 16 个模型（每个任务和标注设定各一个），各有权重、推理代码（`run.sh <输入目录> <输出目录>`）和模型卡 | [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO) |
| 🔁 **训练代码** | 在单张 GPU 上、以固定随机种子从零重新训练这 16 个模型的代码，写明每个阶段的步骤、用时和显存 | [`train/<模型>/`](train) |
| 🧪 **任务包** | 主结果用到的 16 个 [Harbor](https://github.com/harbor-framework/harbor) 任务：harness、verifier 和评分程序。`build.py` 从官方来源下载数据和预训练权重 | [`tasks/<任务>/`](tasks) |
| 🧩 **任务模板** | 留空了任务相关部分的任务包，原样就能作为一个玩具任务跑通 | [`tasks/template/`](tasks/template) |

## 快速上手

需要：带 NVIDIA GPU 的 Linux、Python 3.10+；用任务包还需要 Docker 和 NVIDIA Container Toolkit。下面的模型名就是文件夹名，例如 `oem-full`、`lasers-full`、`pastis-few`。

### 1. 使用发布的模型

```bash
pip install -U huggingface_hub
hf download UTokyo-Yokoya-Lab/RSI4EO --include "oem-full/*" --local-dir rsi4eo-models
cd rsi4eo-models/oem-full && bash run.sh /path/to/images /path/to/predictions
```

每张模型卡写明了输入输出格式、所需的 Python 包，以及模型从 `/opt/checkpoints/` 读取的预训练编码器。构建好的对应任务包（第 2 步）提供了这些。不构建任务包时，也可以只把模型需要的编码器下载到这些路径，例如：

```bash
hf download facebook/dinov2-large --local-dir /opt/checkpoints/hf/dinov2-large
```

[DINOv3 ViT-L/16 SAT-493M](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) 是需要申请访问的仓库：先在它的 Hugging Face 页面上接受许可，再用读取令牌下载。每张模型卡列出了该模型需要的路径和各编码器的来源，包括不在 Hugging Face 上的 torchvision 和 VMamba 权重。

### 2. 从零训练模型

训练在该模型所属任务包的智能体镜像里进行：训练数据在 `/app/data`，预训练编码器在 `/opt/checkpoints`，和智能体当时的环境相同。

```bash
cd tasks/oem-few
python3 build.py --raw /path/to/raw --out ../build/oem-few       # 数据和编码器，见该任务的 README
docker build -t rsi4eo/oem-few ../build/oem-few/environment
docker run --rm --gpus 1 --shm-size 32g \
  -v "$(git rev-parse --show-toplevel)/train/oem-few:/recipe" -v /path/to/scratch:/scratch \
  rsi4eo/oem-few bash -c 'RECIPE=/recipe WORK=/scratch/work OUT=/scratch/out bash /recipe/train.sh'
```

BRIGHT 和 HRSID 的任务包（`bright-*`、`hrsid-*`）在包目录内原地构建（见该任务的 README），第 3 步对它们用 `-p .` 运行 Harbor：

```bash
cd tasks/bright-few
python3 build.py --raw /path/to/raw                              # 不加 --out
docker build -t rsi4eo/bright-few environment
```

`$OUT/main/` 里得到的就是 Hugging Face 上的那个推理包。不同模型在一张 GB200 上训练 5 到 35 小时；每份训练代码的 README 写明了各阶段的用时和显存，以及快速把整条流程走一遍的开关。`citynav-full`、`lasers-full`、`lrsgro-*` 和 `sevir-full` 的视觉语言模型或训练数据太大，不放进镜像：`docker run` 时加上 `../build/<任务>/environment/docker-compose.yaml` 里的挂载。

### 3. 让智能体做一个任务

```bash
cd tasks/oem-few
python3 build.py --raw /path/to/raw --out ../build/oem-few
pip install harbor                                               # Harbor 0.24 或更新

# 参考流程：训练起始方法，并调用一次 verifier
harbor run -p ../build/oem-few -a oracle -n 1 -y

# 换成智能体，例如 Codex；智能体阶段除模型 API 外不联网
export OPENAI_API_KEY=...
harbor run -p ../build/oem-few -a codex -m openai/<model> -n 1 -y \
  --allow-agent-host api.openai.com --ak disable_web_search=true
```

隐藏测试集上的分数在 `jobs/<启动时间>/<trial>/verifier/reward.json`，提交的模型在 `artifacts/methods/main/`，每次调用 verifier 的记录在 `artifacts/selfcheck/submissions.jsonl`。其他智能体（Claude Code 以及 Harbor 支持的任何智能体）、需要注册的数据和 16 个任务包的说明见 [`tasks/README.md`](tasks/README.md)。

### 4. 做自己的任务

```bash
cp -r tasks/template tasks/my-task
```

填好数据划分、题面、起始方法、指标和 `build.py` 即可；verifier、评分程序和对提交模型的隔离都是共用的，已经写好。步骤见 [`tasks/template/README.md`](tasks/template/README.md)。

## 方法

遥感模型至今仍靠人手工打造：每遇到一个新任务，都要由专家设计训练方案，再对着基准反复调优。我们表明，这个循环可以交给智能体来完成。

- **递归自我改进。** 智能体用前几代模型的输出（如伪标签、检查点）训练新一代模型，由 verifier 决定保留哪一代。
- **一个范式覆盖多种设定。** 极少标注学习、免训练适配等长期分开研究的设定，都变成了对 harness 和 verifier 的不同选择。

## 结果

GPT-6-Astra 在 Codex 中用 4 张 GB200、12 小时构建的模型在隐藏测试集上的分数。括号里，少标注模型给出它保留的训练标注比例，全标注模型给出它领先此前最好水平（SOTA）的幅度。↓ 表示越低越好。

| 基准 | 任务 | 指标 | RSI4EO，少标注 | RSI4EO，全标注 | 此前最好水平 |
|---|---|---|---:|---:|---|
| [OpenEarthMap](https://openaccess.thecvf.com/content/WACV2023/html/Xia_OpenEarthMap_A_Benchmark_Dataset_for_Global_High-Resolution_Land_Cover_Mapping_WACV_2023_paper.html) | 土地覆盖制图 | mIoU | 60.0 (0.2%) | **71.6** (+4.1) | 67.5 ([PyramidMamba](https://arxiv.org/abs/2406.10828)) |
| [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) | 建筑损毁评估，光学 + SAR | mIoU | 49.4 (0.5%) | **71.6** (+2.7) | 68.9 ([ensemble](https://doi.org/10.5194/essd-17-6217-2025)) |
| [HRSID](https://doi.org/10.1109/ACCESS.2020.3005861) | SAR 船只实例分割 | mask AP | 50.2 (1.2%) | **68.7** (+4.8) | 63.9 ([LFG-Net](https://github.com/Evarray/LFG-Net), [GCIE-Net](https://www.mdpi.com/2072-4292/18/15/2512)) |
| [PASTIS](https://doi.org/10.1109/ICCV48922.2021.00483) | 作物类型制图，Sentinel-2 时间序列 | mIoU | 50.1 (1.4%) | **69.7** (+2.6) | 67.1 ([Exchanger + Mask2Former](https://arxiv.org/abs/2305.02086)) |
| [Open-Canopy](https://openaccess.thecvf.com/content/CVPR2025/html/Fogel_Open-Canopy_Towards_Very_High_Resolution_Forest_Monitoring_CVPR_2025_paper.html) | 冠层高度估计 | MAE (m) ↓ | 2.72 (1.5%) | **2.44** (−0.08) | 2.52 ([PVTv2](https://doi.org/10.1007/s41095-022-0274-8)) |
| [WHU-Stereo](https://doi.org/10.1109/TGRS.2023.3245205) | 立体匹配 | D1 (%) ↓ |  | **8.95** (−1.05) | 10.00 ([Meta-MRGE](https://doi.org/10.1016/j.isprsjprs.2026.03.017)) |
| [SEVIR](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html) | 降水临近预报 | CSI-M |  | **47.61** (+2.40) | 45.21 ([SimCast](https://arxiv.org/abs/2510.07953)) |
| [LRS-GRO](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html) | 大幅影像视觉问答，免训练 | accuracy | **65.8** (4.3%) | **65.7** (+4.7) | 61.0 ([GazeEarth](https://arxiv.org/abs/2609.31747)) |
| [LaSeRS](https://arxiv.org/abs/2512.20013) | 语言引导分割 | gIoU |  | **78.7** (+8.2) | 70.5 ([FIRM-4B](https://arxiv.org/abs/2608.13980)) |
| [CityNav](https://arxiv.org/abs/2406.14240) | 语言引导的空中导航 | SR (%) |  | **62.38** (+24.61) | 37.77 ([GeoReasoner](https://arxiv.org/abs/2610.41446)) |

- **领先幅度大。** 使用全部标注时，在 CityNav 上成功率领先此前最好水平 24.6 个点，在 LaSeRS 上领先 8.2 gIoU。在 LRS-GRO 上，智能体不训练任何参数，围绕冻结的 Qwen3-VL-8B 搭建的管线就超过了所有已发表方法。
- **标注少。** 在 OpenEarthMap 上，6 张有标注的图（0.2%）就达到 60.0 mIoU；在 LRS-GRO 上，114 道带答案的问题与全部 2,656 道效果相当。
- **成本低。** GPT-6-Astra 一次全标注运行的模型调用费用为 40 到 191 美元，而专家手工开发要几周到几个月。

**更强的智能体构建出更强的模型。** 9 个智能体在只有 6 张标注的 OpenEarthMap 上，用相同的 harness、verifier 和 12 小时预算（测试集 mIoU；起始管线为 34.0）：

| 系列 | 智能体（从旧到新的几代） |
|---|---|
| GPT | GPT-5.5 51.7 → GPT-5.6-Sol 52.2 → GPT-6.1-Sol 59.6；旗舰 GPT-6-Astra **60.0** |
| Kimi | Kimi-K2.6 48.7 → Kimi-K3 57.0 → Kimi-K3.1-Pro 57.2 |
| Qwen3.8（两种规模） | Qwen3.8-27B 39.5，Qwen3.8-Max 51.9 |

### 效果示例

发布的模型在测试样本上的预测。

**OpenEarthMap。** 只用 6 张标注图（`oem-few`）和使用全部标注（`oem-full`）的土地覆盖制图。

<p align="center"><img src="assets/qualitative/oem.jpg" width="100%" alt="oem"></p>

**LRS-GRO。** 关于大幅影像中小目标的问题，旁边是已发表的 GazeEarth 方法的回答。

<p align="center"><img src="assets/qualitative/lrs-gro.jpg" width="100%" alt="lrs-gro"></p>

<details>
<summary><b>更多示例：Open-Canopy、BRIGHT、HRSID、PASTIS、WHU-Stereo、SEVIR、LaSeRS</b></summary>

**Open-Canopy。** 冠层高度估计，旁边是已发表的 PVTv2 模型的预测（由 Open-Canopy 作者公开）。PVTv2 低估了高大林分，高估了稀疏林地。

<p align="center"><img src="assets/qualitative/open-canopy.jpg" width="100%" alt="open-canopy"></p>

**BRIGHT。** 利比亚洪水和夏威夷山火后的建筑损毁，输入是灾前光学影像和灾后 SAR 影像。

<p align="center"><img src="assets/qualitative/bright.jpg" width="100%" alt="bright"></p>

**HRSID。** SAR 影像中港口内和近岸海域的船只实例。

<p align="center"><img src="assets/qualitative/hrsid.jpg" width="100%" alt="hrsid"></p>

**PASTIS。** 由 Sentinel-2 时间序列得到的作物类型；最后一列标出分错的像素。

<p align="center"><img src="assets/qualitative/pastis.png" width="100%" alt="pastis"></p>

**WHU-Stereo。** 高分七号立体像对的视差；最后一列标出误差超过 3 像素的像素。

<p align="center"><img src="assets/qualitative/whu-stereo.jpg" width="100%" alt="whu-stereo"></p>

**SEVIR。** 30 分钟和 60 分钟后的天气雷达预报。

<p align="center"><img src="assets/qualitative/sevir.jpg" width="100%" alt="sevir"></p>

**LaSeRS。** 由自由文本查询得到的分割，其中包括隐含推理的查询：哪座冷却塔正在冒蒸汽。

<p align="center"><img src="assets/qualitative/lasers.jpg" width="100%" alt="lasers"></p>

图中样本来自 [OpenEarthMap](https://open-earth-map.org/attribution.html)（标注和影像沿用各来源的许可，未注明的为 CC BY-NC-SA 4.0）、BRIGHT（标注和光学影像沿用各事件提供方的许可，SAR 为 CC BY 4.0）、HRSID、PASTIS（CC BY 4.0，含修改过的 Copernicus Sentinel 数据）、Open-Canopy（Etalab Open License 2.0）、WHU-Stereo、SEVIR（Registry of Open Data on AWS）、LRS-GRO 和 LaSeRS（Apache-2.0）。再次使用时请引用原数据集，其论文见我们的论文。

</details>

## 模型和任务

每行是主结果中的一个模型：Hugging Face 上的权重、训练代码，以及构建它的那个任务包。

| 模型 | 标注 | 论文 | 发布 | 单卡训练（小时） | 链接 |
|---|---|---:|---:|---:|---|
| OpenEarthMap | 少标注 | 59.98 | 60.14 | 11.9 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-few) · [训练代码](train/oem-few) · [任务包](tasks/oem-few) |
| OpenEarthMap | 全标注 | 71.58 | 71.73 | 5.1 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-full) · [训练代码](train/oem-full) · [任务包](tasks/oem-full) |
| BRIGHT | 少标注 | 49.42 | 46.14 | 9.6 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-few) · [训练代码](train/bright-few) · [任务包](tasks/bright-few) |
| BRIGHT | 全标注 | 71.56 | 71.59 | 19.9 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-full) · [训练代码](train/bright-full) · [任务包](tasks/bright-full) |
| HRSID | 少标注 | 50.18 | 50.02 | 12.6 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-few) · [训练代码](train/hrsid-few) · [任务包](tasks/hrsid-few) |
| HRSID | 全标注 | 68.68 | 68.51 | 14.9 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) · [训练代码](train/hrsid-full) · [任务包](tasks/hrsid-full) |
| PASTIS | 少标注 | 50.13 | 49.25 | 13.5 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-few) · [训练代码](train/pastis-few) · [任务包](tasks/pastis-few) |
| PASTIS | 全标注 | 69.72 | 69.73 | 6.2 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-full) · [训练代码](train/pastis-full) · [任务包](tasks/pastis-full) |
| Open-Canopy (MAE ↓) | 少标注 | 2.723 | 2.722 | 10.4 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-few) · [训练代码](train/ocanopy-few) · [任务包](tasks/ocanopy-few) |
| Open-Canopy (MAE ↓) | 全标注 | 2.435 | 2.436 | 15.4 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-full) · [训练代码](train/ocanopy-full) · [任务包](tasks/ocanopy-full) |
| WHU-Stereo (D1 ↓) | 全标注 | 8.95 | 8.83 | 35.3 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/whustereo-full) · [训练代码](train/whustereo-full) · [任务包](tasks/whustereo-full) |
| SEVIR | 全标注 | 47.61 | 47.60 | 27.7 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/sevir-full) · [训练代码](train/sevir-full) · [任务包](tasks/sevir-full) |
| LRS-GRO | 少标注 | 65.76 | 65.76 | 免训练 | [管线](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-few) · [搭建代码](train/lrsgro-few) · [任务包](tasks/lrsgro-few) |
| LRS-GRO | 全标注 | 65.74 | 65.74 | 免训练 | [管线](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-full) · [搭建代码](train/lrsgro-full) · [任务包](tasks/lrsgro-full) |
| LaSeRS | 全标注 | 78.68 | 79.67 | 13.1 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lasers-full) · [训练代码](train/lasers-full) · [任务包](tasks/lasers-full) |
| CityNav | 全标注 | 62.38 | 62.47 | 6.8 | [权重](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/citynav-full) · [训练代码](train/citynav-full) · [任务包](tasks/citynav-full) |

"论文"和"发布"分别是论文中的模型和发布的权重在隐藏测试集上的分数，指标同结果表。每个发布的模型都用 `train/` 中的代码在一张 NVIDIA GB200 GPU 上、以固定随机种子从零重新训练，用时见表。少标注 BRIGHT 在不同运行之间波动较大：GPU 训练不是逐位确定的，而它从 14 对标注出发做 10 轮自训练，会放大微小的数值差异。

## 许可

- **代码**（含任务包）：[MIT License](LICENSE)。
- **模型权重**：[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)；两个 OpenEarthMap 模型、两个 BRIGHT 模型和 CityNav 模型跟随各自数据的许可（OpenEarthMap、BRIGHT，以及 CityNav 场景所来自的 SensatUrban），用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。用到 DINOv3 的模型还须遵守 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)，各自在 Hugging Face 上的文件夹里附有副本。
- 其他预训练模型和数据集沿用各自的许可。

## 引用

```bibtex
@article{zhao2026rsi4eo,
  title   = {The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement},
  author  = {Zhao, Sijie and Zhou, Zeqi and Qi, Heli and Fu, Xuanchao and Liu, Minghao and Zheng, Zhuo and Xia, Junshi and Wang, Junjue and Xuan, Weihao and Yokoya, Naoto},
  journal = {arXiv preprint arXiv:2610.18845},
  year    = {2026}
}
```

## 联系

有问题请提 [issue](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/issues)，或联系通讯作者。
