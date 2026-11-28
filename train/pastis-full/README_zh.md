[English](README.md) | [简体中文](README_zh.md)

# PASTIS 作物类型分割：训练

在每个进程一块 GPU 上，训练一个用于 Sentinel-2 时间序列（[PASTIS](https://github.com/VSainteuf/pastis-benchmark)，128 × 128 样块，十个波段，真实采集日期）的 19 类作物类型分割集成中的 25 个网络，并组装与权重一同发布的推理目录（`main/`）。

> **运行环境**：在任务包 [`tasks/pastis-full/`](../../tasks/pastis-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 数据和预训练权重

* `PASTIS_TRAIN`（默认 `/app/data/train`）中的有标注训练序列：1,455 个样块，`inputs/S2_<id>.npy`（int16，`T × 10 × 128 × 128`）、`inputs/metadata.json`（`{"<id>": {"dates": [YYYYMMDD, ...], "tile": ...}}`）和 `labels/<id>.png`（类别 ID 0–18，19 = 无效）。
* 来自 torchvision 的 ImageNet ResNet 权重，放在 `/opt/checkpoints/torch/hub/checkpoints/`：[`resnet18-f37072fd.pth`](https://download.pytorch.org/models/resnet18-f37072fd.pth)、[`resnet34-b627a593.pth`](https://download.pytorch.org/models/resnet34-b627a593.pth)、[`resnet50-11ad3fa6.pth`](https://download.pytorch.org/models/resnet50-11ad3fa6.pth)。
* 冻结的编码器：[facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) 放在 `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m`，[facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) 放在 `/opt/checkpoints/hf/dinov2-large`。
* Python 3，带 PyTorch 2.14.1（CUDA 13.0）、torchvision、transformers 5.19、NumPy、SciPy、scikit-image、OpenCV、Pillow。

## 单卡运行

```sh
OUT=/path/to/output WORK=/path/to/work ./train.sh          # everything, in order
OUT=/path/to/output PASTIS_SMOKE=1 ./train.sh                # quick pipeline test (32 patches, 20 steps per network)
```

环境变量：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `OUT` | （必填） | 输出根目录；推理目录写到 `$OUT/main` |
| `WORK` | `$OUT/work` | 代码副本、检查点、日志和阶段标记（`$WORK/run`） |
| `PASTIS_TRAIN` | `/app/data/train` | 有标注的训练序列 |
| `PASTIS_CACHE` | `$WORK/cache` | 缓存的季节合成影像和冻结编码器的特征，约 190 GB |
| `PASTIS_CUDNN_DETERMINISTIC` | `1` | 确定性的 cuDNN kernel（`0` 允许自动调优） |
| `PASTIS_SMOKE`、`PASTIS_SMOKE_PER_TILE` | `0`、`8` | 在每个 Sentinel-2 分幅的少量样块上做流程测试 |

用 `$OUT/main/run.sh <input_dir> <output_dir>` 运行推理目录。

## 阶段

1. 统计训练标签中每个样块的各类像素数（`make_label_counts.py`）。
2. 缓存：18 段和 32 段的云加权季节合成影像；DINOv3 最后一层特征（八种翻转/旋转），以及六个季节 RGB 合成影像的 DINOv3 / DINOv2 多层特征。
3. 在全部有标注样块上训练的 18 个网络（`configs/members.tsv` 列出了每个网络的全部参数和随机种子）：UTAE、带联合光谱/日期层的像素时序 U-Net、季节合成 U-Net、一个时间卷积网络、一个紧凑型 UTAE、一个 DINOv3 季节 U-Net，以及使用 ImageNet ResNet-18/34/50 编码器的时序 U-Net。AdamW，预热加余弦学习率，权重 EMA，类别加权交叉熵加 Dice（部分网络再加 Lovász），旋转/翻转、采集子集、马赛克和复制粘贴增强；bf16 autocast。
4. 从阶段 3 的网络初始化的 7 个网络：对四个带联合层的像素时序网络用 Lovász 损失做的微调，以及在冻结的像素时序网络之上训练的 DINOv3 / DINOv2 融合头。
5. 在全部有标注样块上重新计算四个 ResNet 编码器网络的批归一化统计量。
6. 对两个 UTAE 网络取三个后期检查点的权重平均。
7. 组装 `$OUT/main`：推理代码（`infer/`）、`configs/ensemble.json` 和 25 个网络。

`configs/ensemble.json` 保存固定的推理超参数：各网络家族的逐类权重、推理视图（全部采集，部分网络另加 32 或 40 个均匀间隔的采集；四种旋转）、类别概率的光谱双边平滑，以及逐类概率缩放系数。

## 并行作业

`train.sh [group]` 运行一个分组；所有分组共用 `WORK`，每个网络的训练方式与串行运行时完全相同（相同的参数和随机种子）。

| 分组 | 网络（按顺序） | 依赖 | 墙钟时间 |
|---|---|---|---|
| `cache` | 标签统计和特征缓存 | – | 28 min |
| `g1` | pixel_joint_full0 → joint_lovasz_full0 → jointdino2_full0 | `cache` | 31 min |
| `g2` | pixel_joint_full1 → joint_lovasz_full1；dino_full0 | `cache` | 36 min |
| `g3` | preutae34_full0（+ BN）；utae_full1（+ 平均）；utae_full2（+ 平均）；smallseason_full0 | `cache` | 67 min |
| `g4` | preutae_full0（+ BN）；compact_full0 | `cache` | 33 min |
| `g5` | pixel_full1；pixel_full0 → pixelmultidino_full0；tcn_full0 | `cache` | 56 min |
| `g6` | pixel_joint_full3 → joint_lovasz_full3 → jointdino2_full1；pixel_joint_full2 → joint_lovasz_full2；pixel_joint_all_full0 | `cache` | 73 min |
| `g7` | preutae50_full0（+ BN）；preutae50_full1（+ BN）；utae_full3 | `cache` | 48 min |
| `assemble` | 构建 `$OUT/main` | `g1` … `g7` | < 1 min |

已完成的阶段会在 `$WORK/run/done/` 中留下标记，再次启动分组时会跳过。

## 确定性

每个网络的随机种子是固定的（`configs/members.tsv` 中的 `--seed`）；数据加载器的生成器使用同一个随机种子，批归一化的重新校准使用随机种子 4919。cuDNN 以确定性模式运行；原子加法和 `torch.compile` kernel 仍不是逐位确定的，所以重复训练得到的权重会略有不同。

## 时间和显存（NVIDIA GB200，每个作业一块 GPU）

| | 墙钟时间 | 显存峰值 |
|---|---|---|
| 串行（`all`） | 6.2 h（缓存 28 min，网络 5.7 h） | 最大的网络：PyTorch 已分配 41.7 GiB / 已预留 50.2 GiB（设备上约 51 GiB） |
| 并行（9 个作业，最长的链） | 最长的链 1.7 h（缓存 28 min + 分组 g6 73 min） | |
| GPU 小时合计 | 6.2 | |

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-full) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
