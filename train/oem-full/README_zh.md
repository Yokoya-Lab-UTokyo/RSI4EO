[English](README.md) | [简体中文](README_zh.md)

# OpenEarthMap 土地覆盖（全部标注）：训练

`train.sh` 用 2,700 张有标注的训练图块和预训练编码器，在**单块 GPU** 上训练 OpenEarthMap 8 类土地覆盖模型的六个分割网络，并组装推理包（`run.sh`、推理代码、`inference.json`、权重）。

> **运行环境**：在任务包 [`tasks/oem-full/`](../../tasks/oem-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh            # all stages, in order
# -> $OUT/main/run.sh <input_dir> <output_dir>
```

## 输入

路径在代码中是固定的：

| 路径 | 内容 | 来源 |
|---|---|---|
| `/app/data/train/images/<city>_<id>.tif` | 2,700 张 RGB 图块（8 位 GeoTIFF） | OpenEarthMap |
| `/app/data/train/labels/<city>_<id>.png` | 标注，取值 1–8（0 = 无数据） | OpenEarthMap |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/` | DINOv3 ViT-L/16，SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/hf/dinov2-large/` | DINOv2 ViT-L/14 | Hugging Face `facebook/dinov2-large` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth` | ResNet-34，ImageNet | torchvision |

文件名的格式为 `<city>_<id>.tif`，最后一个下划线之前的前缀是城市名。

软件：Python 3、带 CUDA 的 PyTorch、torchvision、支持 DINOv3 的 `transformers`、NumPy、Pillow、OpenCV。

## 模型

六个网络的几何平均集成（ViT 编码器、DPT 或 UPerNet 解码器、ResNet-34 细节分支）。每个网络都用重叠窗口、翻转和旋转进行推理，其中三个网络还用三种图像尺度。`configs/inference.json` 列出了各网络、窗口大小、视图和集成权重（固定超参数）。

| 网络（`main/weights/`） | 编码器 / 解码器 | 阶段 |
|---|---|---|
| `sat_context_all_2000.pt` | DINOv3-SAT / DPT | 6 → 7 |
| `v2_all_last.pt` | DINOv2 / DPT | 1 → 2 |
| `v2_fresh_average.pt` | DINOv2 / DPT | 4（第 10k、12k、14k 更新步权重的平均） |
| `v2_strong_8000.pt` | DINOv2 / DPT，256 通道 | 5 |
| `v2_large_1000.pt` | DINOv2 / DPT | 1 → 3 |
| `v2_uper_late_all_2000.pt` | DINOv2 / UPerNet，256 通道 | 8 → 9 |

## 阶段

每个阶段是对 `src/<code>/train_dino.py` 的一次调用，参数见 `train.sh`。每个阶段使用训练、模型和数据代码各自的一份快照（`src/rev_a` … `src/rev_g`）；较晚的快照加入了后面阶段用到的选项。所有网络都保留 EMA 权重（衰减 0.999；阶段 5 为 0.9997），使用带逐层学习率衰减、预热和余弦调度的 AdamW，损失为交叉熵 + 0.5 Dice + 0.3 辅助损失，并使用 bf16 autocast。从一个阶段取出的权重是指定更新步的 EMA 权重。

“2,530 张图块”指训练集去掉固定的一组 170 张图块（`dino_data.get_split`，随机种子 493）后剩下的部分，这 170 张图块在每个阶段也用于训练期间的诊断；“all”指全部 2,700 张图块。

| 阶段 | 代码 | 训练名称 | 数据 | 使用的更新步（调度长度） | 批量 × 数据流 | 裁剪尺寸 | 随机种子 | 起点 |
|---|---|---|---|---|---|---|---|---|
| 1 | rev_a | dino_v2 | 2,530 | 10,000（14,000） | 12 × 2 | 512 | 902 | 编码器 |
| 2 | rev_b | v2_all | all | 5,000（5,000） | 12 × 2 | 512 | 9301 | 阶段 1 |
| 3 | rev_e | v2_large | 2,530 | 1,000（8,000） | 8 × 2 | 768 | 8076 | 阶段 1 |
| 4 | rev_d | v2_full_scratch | all | 14,000（14,000） | 12 × 2 | 512 | 902 | 编码器 |
| 5 | rev_c | v2_strong | 2,530 | 8,000（30,000） | 12 × 2 | 640 | 8117 | 编码器 |
| 6 | rev_e | sat_full_scratch | all | 8,000（12,000） | 8 × 2 | 768 | 2067 | 编码器 |
| 7 | rev_g | sat_context_all | all | 2,000（6,000） | 4 × 2 | 1024 | 8261 | 阶段 6 |
| 8 | rev_f | v2_uper | 2,530 | 12,000（18,000） | 8 × 2 | 640 | 5549 | 编码器 |
| 9 | rev_g | v2_uper_late_all | all | 2,000（4,000） | 6 × 2 | 768 | 8569 | 阶段 8 |

## 单块 GPU

每个更新步对两个数据流的梯度取平均，与两个数据并行进程的做法相同（`src/common/rank_emulation.py`）：

* `--grad-accum 2`：一个更新步的两个微批次依次计算，梯度取平均，因此有效批量、学习率和更新步数都与上表一致。每个数据流有自己的数据顺序（数据集随机种子 + 10000 × 数据流编号）、自己的 Python/NumPy/CPU/CUDA 随机状态和自己的 BatchNorm 统计量；BatchNorm 统计量在每次评估时跨数据流取平均。
* `--stop-step N`：在第 N 个更新步之后停止；学习率调度按 `--steps` 计算。
* `--deterministic 1`（默认）：`cudnn.deterministic=True`、`cudnn.benchmark=False`。在 GB200 上这不会带来可测量的速度损失。`DETERMINISTIC=0` 可将其关闭。

所有随机种子都是固定的（见上表；`PYTHONHASHSEED=0`）。GPU 内核并非全部是确定性的，因此重复训练得到的权重很接近，但不是逐位相同。

## 并行运行各条链

九个阶段组成五条相互独立的链。`train.sh <group>` 运行其中一条，因此它们可以作为五个共用同一个 `$WORK` 的单卡作业运行；五条都完成后，再用 `train.sh assemble` 构建 `$OUT/main`。不带参数（或带 `all`）时，所有阶段在一个作业中依次运行。完成的阶段会留下 `$WORK/stages/<run>/DONE`，作业重新启动时会跳过这些阶段。

| 组 | 阶段 | 产出 | 单块 GB200 上的用时 |
|---|---|---|---|
| `dinov2` | 1、2、3 | `v2_all_last.pt`、`v2_large_1000.pt` | 67 分钟 |
| `strong` | 5 | `v2_strong_8000.pt` | 51 分钟 |
| `fresh` | 4 | `v2_fresh_average.pt` | 55 分钟 |
| `sat` | 6、7 | `sat_context_all_2000.pt` | 62 分钟 |
| `uper` | 8、9 | `v2_uper_late_all_2000.pt` | 71 分钟 |
| `assemble` | — | `$OUT/main` | < 1 分钟 |

## 资源

在 NVIDIA GB200 GPU 上测得（每个作业一块），使用确定性 cuDNN 设置：

- 训练：总计约 5.1 GPU 小时；五个组作为并行作业运行时，墙钟时间约 1 小时 40 分钟（含测试图块的推理）。
- 显存峰值：因阶段而异，为 32–45 GB（阶段 5 为 45 GB）。
- `$WORK` 占用磁盘：约 34 GB。
- 500 张测试图块的推理：单卡约 19 分钟，显存峰值约 13 GB。
- 所得模型的测试 mIoU：0.7173。

`SMOKE=1` 让每个阶段只运行 `SMOKE_STEPS` 个更新步（默认 4）并做一次评估，用于快速测试整条链。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-full) 上，沿用 OpenEarthMap 数据的许可，以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
