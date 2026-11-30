[English](README.md) | [简体中文](README_zh.md)

# CityNav 语言目标空中导航（全部训练数据）：从头训练

`train.sh` 在**单块 GPU** 上，用 22,001 个训练回合（24 个场景）和公开的预训练骨干网络，训练 CityNav 导航策略中所有需要学习的组件，然后在 `$OUT/main/` 中组装推理包（入口 `run.sh INPUT_DIR OUTPUT_DIR`，见模型卡）。

> **运行环境**：在任务包 [`tasks/citynav-full/`](../../tasks/citynav-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 目录结构

| 路径 | 内容 |
|---|---|
| `train.sh` | 入口，按顺序运行下面各阶段。 |
| `stages/<stage>/` | 各阶段的训练代码（后面的阶段使用 `train_vlm.py`、`train_mdn.py` 和数据代码的扩展版本）。 |
| `tools/seeded_run.py` | 以固定随机种子和确定性 cuDNN 启动一个阶段。 |
| `infer/` | 推理代码，原样复制到 `$OUT/main/`。 |

## 输入

| 内容 | 位置 |
|---|---|
| 训练集（回合、场景栅格、物体标注） | `/app/data/train/` |
| Qwen3-VL-2B/4B/8B-Instruct、DINOv3 ViT-L/16 SAT-493M | `/opt/checkpoints/hf/` |
| CityNav 模拟器和几何工具包 | `/opt/citynav/` |
| 可写的缓存目录 | `/app/cache/` |

## 用法

```
RECIPE=$PWD WORK=/path/to/scratch OUT=/path/to/out CUDA_VISIBLE_DEVICES=0 bash train.sh
SMOKE_TEST=1 RECIPE=$PWD WORK=... OUT=... bash train.sh      # few items and steps per stage: checks the chain
```

阶段脚本中自带随机种子的，使用自己的随机种子；其余一律用 `TRAIN_SEED`（默认 20261124）设定。cuDNN 以确定性模式运行。

## 阶段

| # | 阶段 | 代码 | 输出 |
|---|---|---|---|
| 1 | 几何图、地标图和检测图；Qwen3-VL-2B 语言特征（3 个分片） | `01_features` | `/app/cache/geometry_*.npz`、`text_*.npz` |
| 2 | 在留出 4 个场景后剩下的 20 个场景上训练空间先验（30 个 epoch），以及在全部 24 个场景上训练（25 个 epoch） | `02_prior` | `prior_disjoint.pt`、`prior_all.pt` |
| 3 | 用场景不相交的先验生成训练回合的先验图 | `03_prior_cache` | `/app/cache/prior_*.npy` |
| 4 | 场景栅格的 DINOv3 特征 | `04_vision_features` | `/app/cache/vision_*.npy` |
| 5 | 视觉精修器，全部场景，16 个 epoch | `05_visual_refiner` | `visual_masked_all.pt` |
| 6 | Qwen3-VL-4B LoRA 定位器，场景不相交，3 个 epoch，有效批量 16 | `06_vlm4` | `vlm4_disjoint_epoch1` |
| 7 | 4B 编码器上的混合密度头，3 个 epoch | `07_density_scene_disjoint` | `mdn4_disjoint` |
| 8 | 附加物体描述的结构化字段（Qwen3-VL-2B，贪心解码） | `08_extra_descriptions` | `/app/cache/extra_episodes.json` |
| 9 | 在全部场景上加入附加描述训练密度模型，2 个 epoch | `09_density_all` | `mdn_all_epoch1` |
| 10 | 在 1,280 像素特征上重新拟合密度头，35 个 epoch | `10_density_head1280` | `mdn_all1_head1280_nll` |
| 11 | 以 1,280 像素输入对编码器和头微调 500 步 | `11_density_highres` | `mdn_highres_all500` |
| 12 | 从基础模型出发的 Qwen3-VL-8B LoRA 坐标模型，全部场景，3 个 epoch，有效批量 16 | `12_vlm8` | `vlm8_clean_all_epoch2` |

推理包包含 `prior.pt`（全场景先验）、`visual_masked_all.pt`、`vlm8_clean_all_epoch2/` 和 `mdn_highres_all500/`，以及 `infer/` 中的推理代码。

## 用时和显存（一块 GB200 GPU）

| 阶段 | 分钟 |
|---|---|
| 1–5（特征、先验、视觉精修器） | 8 |
| 6（4B LoRA） | 83 |
| 7（密度头） | 80 |
| 8（附加描述） | 19 |
| 9（密度模型，全部场景） | 78 |
| 10（重新拟合头） | 23 |
| 11（1,280 像素微调） | 17 |
| 12（8B LoRA） | 103 |

共 6.8 GPU 小时。显存峰值 102 GB（阶段 6）。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/citynav-full) 上，沿用 CityNav 场景所来自的 SensatUrban 数据的许可，以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
