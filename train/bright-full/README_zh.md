[English](README.md) | [简体中文](README_zh.md)

# BRIGHT 建筑损毁（光学 + SAR），全部标注：从头训练

`train.sh` 在**一块 GPU** 上，用提供的 2,918 对训练图像和预训练编码器（卫星 DINOv3 ViT-L/16、DINOv2 ViT-L、ResNet-34/50/101、Swin-T、VMamba-T）训练最终集成中的每个网络，然后在 `$OUT/main/` 中组装推理流程。`$OUT/main/run.sh INPUT_DIR OUTPUT_DIR` 为每一对 `pre/NAME.tif` + `post/NAME.tif` 写出一张 8 位类别掩码（0 背景，1 完好，2 受损，3 损毁）。

> **运行环境**：在任务包 [`tasks/bright-full/`](../../tasks/bright-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 目录结构

| 路径 | 内容 |
|---|---|
| `train.sh` | 入口。按顺序运行下面的各阶段，或只运行其中一个分组（见“用法”）；已完成的阶段在 `.done/` 中标记，重新运行时跳过。 |
| `tools/` | 数据准备：训练缓存和留出集划分、投影后的图块坐标、事件子集。 |
| `stages/<stage>/` | 每个阶段的训练代码（不同阶段使用不同版本的 `train_net.py` / `net.py`），外加一处通用的单卡改动，见下文。 |
| `common/vrank.py` | 在单卡上执行 4 进程数据并行训练。 |
| `infer/` | 推理代码和集成配置（`ensemble.json`），原样复制到 `$OUT/main/`。 |

## 阶段

| 阶段 | 网络 | 初始化 | 使用的步数（计划总步数） |
|---|---|---|---|
| data | 缓存、元数据、地理统计、建筑区域 | — | — |
| base | R34 + 卫星 DINOv3 | 预训练编码器 | 3,000（12,000） |
| geo | + 投影坐标 | base | 2,000 和 6,000（24,000） |
| geo_all | + 学习得到的地理先验，全部图像对 | geo @2k + 10k 步的先验预训练 | 4,000（8,000） |
| swin | Swin-T + DINOv3 | 预训练 | 4,000 和 6,000（16,000），权重平均 |
| swin_all | Swin-T，全部图像对 | swin 的平均权重 | 2,000（5,000） |
| vmamba | VMamba-T + DINOv3 | 预训练 | 8,000（14,000） |
| dual | R34 + 光学 DINOv3 + SAR DINOv3，全部图像对 | geo @2k + 预训练的 SAR 分支 | 4,000（8,000） |
| dino2 / r101 | DINOv2 + R50，之后加深为 R101 | 预训练 / R50 @4k | 4,000（12,000）/ 2,000（4,000） |
| hybrid | Swin-T 光学 + VMamba-T SAR | swin_all @2k + vmamba @8k | 2,000（4,000） |
| specialist | 在墨西哥、乌克兰和利比亚图像对上微调的 hybrid | hybrid @2k | 1,500（2,500） |
| region | 成对图像的区域分类器 | geo @2k 的编码器 | 2,000（8,000），然后在全部图像对上训练 3,000 |
| region_sar | 区域分类器 + SAR DINOv3 | region + dual @4k | 1,500（2,500）；归一化统计量取第 1,000/1,500 步的平均 |

学习率调度总是按完整的计划长度设定；训练在所用检查点对应的那一步停止。保存的权重是参数的指数滑动平均。

## 单卡执行

各调度是按 4 进程数据并行训练（`torchrun --nproc_per_node=4`，DistributedDataParallel）定义的。`common/vrank.py` 在一块 GPU 上执行相同的计算，不改动任何超参数：

* 每个优化器更新步依次处理四个进程各自的批次（样本相同，顺序与 `DistributedSampler(shuffle=False)` 相同），梯度取它们的平均；
* 四个虚拟进程各自保留自己的批归一化滑动统计量和 CUDA 随机数流；保存的检查点使用进程 0 的统计量，设置了 `--average-bn` 时使用它们的平均；
* 原本在进程间求和的 Dice 统计量（`--global-dice`）先做一遍不求梯度的计算、收集各进程的和，从而精确算出；
* 墙钟时间保护（`--max-seconds`）被禁用；所用的检查点都没有受到它的影响。

随机种子：每次训练有自己的随机种子（`--seed`）；创建新层的三个初始化脚本使用随机种子 20261124。cuDNN 以确定性模式运行。

## 用法

```
OUT=/path/to/out bash train.sh                          # everything, in order
OUT=/path/to/out bash train.sh <group>                  # one group (or TRAIN_STAGE=<group>)
SMOKE_TEST=1 OUT=/path/to/out bash train.sh            # 30 steps per training: checks the chain
```

各分组作为独立的单卡作业运行，共用两个工作目录；每个分组会检查它依赖的分组是否已完成，否则以退出码 3 停止。

| 分组 | 依赖 | 阶段 |
|---|---|---|
| prep | — | 数据准备 |
| geo | prep | base、geo |
| swin | prep | swin、swin_all |
| vmamba | prep | vmamba |
| dino2 | prep | dino2、r101 |
| dual | geo | dual |
| side | geo | geo_all、region |
| hybrid | swin、vmamba | hybrid、specialist |
| final | dual、side、dino2、hybrid | region_sar，然后组装 `$OUT/main` |

最长的链是 prep → swin → hybrid → final。

容器内预期的输入：`/app/data/train/{pre,post,labels}`、`/opt/checkpoints`、`/opt/reference/ChangeMamba`（VMamba 代码；必须装好 selective-scan CUDA kernel）。

## 时间和显存（每个分组一块 GB200 GPU）

| 分组 | 小时 |
|---|---|
| prep | 0.0 |
| geo | 3.5 |
| swin | 4.2 |
| vmamba | 3.0 |
| dino2 | 3.1 |
| dual | 1.4 |
| side | 2.1 |
| hybrid | 2.2 |
| final | 0.2 |

训练共 19.9 GPU 小时；各分组作为并行作业运行时，最长的链约需 6.7 h。单个训练作业的显存峰值：41 GB。

两个工作目录 `/app/cache`（训练缓存，约 20 GB）和 `/app/methods/main`（元数据、权重、日志）必须可写，并由同一次训练的所有分组共用。训练数据：`/app/data/train/{pre,post,labels}`（BRIGHT 训练图像对）；预训练编码器和 ChangeMamba 代码放在模型卡列出的路径上。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-full) 上，沿用 BRIGHT 数据的许可，以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
