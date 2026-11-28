[English](README.md) | [简体中文](README_zh.md)

# Open-Canopy 冠层高度（全部标注）：训练

`train.sh` 在**一块 GPU** 上训练最终的三网络高度回归集成背后的四个网络，并在 `$OUT/main` 中组装推理包（`run.sh`、推理代码、`configs/inference.json`、三个权重文件）。输入是 SPOT 6-7 的四波段图块（红、绿、蓝、近红外，1.5 m）；输出是以分米为单位的 uint16 高度图。

> **运行环境**：在任务包 [`tasks/ocanopy-full/`](../../tasks/ocanopy-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh      # all stages, in order
SMOKE_TEST=1 OUT=... WORK=... bash train.sh                   # short end-to-end test (60 steps per run)
bash $OUT/main/run.sh <input_dir> <output_dir>                # inference
```

`train.sh` 会跳过 `$WORK` 中已有 `weights/<run>.done` 标记的训练，所以训练中断后，用同一个 `WORK` 再调用一次即可接着训练。

## 输入

路径在代码中是固定的：

| 路径 | 内容 | 来源 |
|---|---|---|
| `/app/data/train/images/<id>.tif` | 66,339 个训练图块，667 x 667 像素（1 km x 1 km），4 波段 `uint8` | Open-Canopy 训练集划分 |
| `/app/data/train/heights/<id>.png` | 每个图块的高度图，16 位，单位为分米 | Open-Canopy（LiDAR HD） |
| `/app/data/train/masks/<id>.png` | 每张高度图中参与计分的像素（8 位，非零 = 计分） | Open-Canopy |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/model.safetensors` | DINOv3 ViT-L/16，SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/hf/dinov2-large/model.safetensors` | DINOv2 ViT-L/14 | Hugging Face `facebook/dinov2-large` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet50-11ad3fa6.pth`、`resnet18-f37072fd.pth` | ResNet-50 / ResNet-18，ImageNet | torchvision |

Open-Canopy：<https://huggingface.co/datasets/AI4Forest/Open-Canopy>（<https://arxiv.org/abs/2407.09392>）。

软件：Python 3、带 CUDA 的 PyTorch、torchvision、safetensors、tifffile、OpenCV、NumPy。

## 模型和训练

`CanopyNet`（`src/canopy_model.py`）：DINOv3 ViT-L/16 或 DINOv2 ViT-L/14 编码器，其 patch embedding 接收全部四个波段（近红外对应的滤波器初始化为零）；一个作用于四个波段的 ResNet-50 或 ResNet-18 细节分支；FPN 式融合；以及一个全分辨率回归头（可选像素细化器）。

训练（`src/train_canopy.py`）：对以米为单位的高度计算带掩码的 L1 损失；AdamW（对矩阵参数施加 0.02 的权重衰减）；编码器分层学习率；线性预热后余弦衰减到 8 %；梯度裁剪阈值为 5；每 5 步更新一次的权重 EMA；bf16 autocast；`torch.compile`；cuDNN 确定性模式。每个优化器更新步用 4 个微批次做梯度累积，并按整步的有效像素数归一化（等价于 4 卡数据并行）；批归一化统计量按微批次槽位分别保存，每次评估前取平均。随机裁剪（每个样本单独设随机种子），加 D4 旋转/翻转和轻微的颜色抖动。

从训练图块中抽出固定的 768 个图块作为留出集（`make_split`，随机种子 1729）；其余 65,571 个图块用于训练每个网络。每 2,000 步在留出集上评估模型及其 EMA，两者中较好的一个在有提升时保存为 `weights/<run>_best.pt`。

最终流程用固定权重对阶段 2、3、4 的网络在多个测试时视图上取平均，再施加固定的仿射校正（`infer/configs/inference.json`）。

## 阶段

| # | 训练 | 架构 | 初始化 | 步数 | 裁剪尺寸 | 微批次（x 4） | 随机种子 |
|---|---|---|---|---|---|---|---|
| 1 | `dinov3_r50` | DINOv3 + ResNet-50，全分辨率头 | 预训练编码器 | 40,000 | 448 | 32 | 73 |
| 2 | `dinov3_r50_hr` | 同上，float32 输出头 | 阶段 1 的最佳权重 | 14,000 | 640 | 16 | 73 |
| 3 | `dinov2_r18` | DINOv2 + ResNet-18，像素细化器 | 预训练编码器 | 40,000 | 560 | 16 | 117 |
| 4 | `dinov2_r18_hr` | 同上 | 阶段 3 的最佳权重 | 14,000 | 672 | 16 | 117 |

学习率（头 / 编码器 / ResNet）和预热步数：阶段 1 为 6e-4 / 6e-5 / 3e-4，750；阶段 2 为 1.8e-4 / 8e-6 / 6e-5，500；阶段 3 为 4e-4 / 3e-5 / 1.5e-4，750；阶段 4 为 1.2e-4 / 6e-6 / 4e-5，500。随机种子用于权重初始化和数据采样。

## 两条链并行运行

阶段 1-2 和阶段 3-4 相互独立。`train.sh` 接受一个可选的分组参数，因此可以把工作拆成三个共用同一个 `WORK` 和 `OUT` 的单卡作业：

```sh
bash train.sh dinov3      # stages 1-2   } in parallel
bash train.sh dinov2      # stages 3-4   }
bash train.sh assemble    # after both: writes $OUT/main
```

## 单卡开销（NVIDIA GB200）

| 分组 | 训练 | 墙钟时间 | 显存峰值 |
|---|---|---|---|
| `dinov3` | `dinov3_r50` | 5.6 h | 45 GB |
| | `dinov3_r50_hr` | 2.1 h | 46 GB |
| `dinov2` | `dinov2_r18` | 5.0 h | 36 GB |
| | `dinov2_r18_hr` | 2.6 h | 49 GB |
| 全部 | 训练 | 15.4 GPU 小时（两组并行时约 7.7 h） | |

在 13,675 个测试图块上推理，单卡约需 1.25 h，显存最多约 14 GB。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-full) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
