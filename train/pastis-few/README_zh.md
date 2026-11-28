[English](README.md) | [简体中文](README_zh.md)

# pastis-few：训练

在一块 GPU 上，用 20 个有标注序列和 1,435 个无标注序列，训练对 Sentinel-2 时间序列（PASTIS 格式）做 19 类作物类型分割的四网络集成，并把推理流程写到 `$OUT/main`（`run.sh` -> `runtime_218/run.sh` -> `infer.py`）。训练得到的权重和推理代码也在 Hugging Face 上（`pastis-few/` 文件夹）。

> **运行环境**：在任务包 [`tasks/pastis-few/`](../../tasks/pastis-few) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 数据和预训练权重

| 容器中的路径 | 内容 |
|---|---|
| `/app/data/train/inputs/S2_<id>.npy`、`metadata.json` | 1,455 个序列（int16，`T × 10 × 128 × 128`）；每个序列的采集日期 |
| `/app/data/train/labels/<id>.png` | 20 个序列的标注（类别 ID 0–18） |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m` | 在 SAT-493M 上预训练的 DINOv3 ViT-L/16（Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m`），一个中间模型用到它 |
| `/app/cache`、`/app/pseudo` | 存放特征缓存和伪标签的可写文件夹（代码中是固定路径；按 `binds.txt` 把 `$WORK` 下的文件夹挂载到这里，例如 `docker run -v $WORK/cache:/app/cache`） |

Python 3.12，以及 PyTorch 2.14.1（CUDA 13.0）、NumPy、SciPy、scikit-image、transformers 和 Pillow。

## 流程

`tools/stages.py` 按依赖顺序列出 71 个阶段：38 次训练、12 组伪标签、4 组图平滑后的标签、5 个特征和嵌入缓存、11 次权重初始化和标签混合，以及 1 个文件夹别名。

1. 所有序列的特征缓存；在 20 个有标注序列上训练两个季节网络和一个 U-TAE 网络。
2. 多轮打伪标签：一个集成（`configs/teacher*.json`）给所有序列打标签；新网络在有标注序列和带伪标签的序列上一起训练（置信度阈值、CutMix/ClassMix、温度）；它们的预测组成下一轮的集成。
3. 在所有序列上对时间编码器（宽度 32 到 192）做自监督预训练，之后做有监督和半监督拟合。
4. 在超像素分块和学到的嵌入上对伪标签做图平滑。
5. 推理集成中的四个网络（宽度 144、192 和 96，以及一个混合模型）。

每条命令和步数都是 `tools/stages.py` 中的固定超参数，每个阶段的随机种子都固定在 `configs/seeds.json` 中；后面的阶段用到某次训练中途的检查点时，那次训练保存该步后就停止（学习率调度仍按完整的 `--steps` 走）。集成成员、集成权重和逐类缩放系数固定在 `configs/` 和 `infer/runtime_218/inference.json` 中。

每个阶段运行训练脚本的一个特定版本：`code/versions/<file>/<version>.py` 存放这些版本，`code/epochs.json` 把每个阶段的代码版本对应到具体文件，`code/MANIFEST.tsv` 列出它们的 sha256。`steps/` 存放简短的初始化和标签混合脚本。

## 运行

```
OUT=<output folder> WORK=<work folder> bash train.sh                  # all stages in one job, then assembly
SMOKE_TEST=1 OUT=... WORK=... bash train.sh                          # short test: 20 steps per stage, 40 series
```

`$WORK` 保存缓存、伪标签、检查点和日志（`logs/repro_<stage>.log`）。完成的阶段会留下 `$WORK/done/<stage>`，重新启动时跳过。
环境变量：`TRAIN_SEED`（权重初始化和数据采样的随机种子，默认 20261125）；`CUDNN_DETERMINISTIC`（1：`cudnn.deterministic=True`、`cudnn.benchmark=False`，默认）；`STRICT_DETERMINISTIC`（1，默认：`torch.use_deterministic_algorithms(True)` 加上确定性形式的交叉熵损失，使同一硬件上的两次训练得到逐字节相同的检查点；这改变的是计算的执行方式，不是模型：结构、损失公式和超参数都不变；0：只用 cuDNN 的设置）；`TRAIN_SEEDS_FILE`（各阶段的随机种子，默认 `configs/seeds.json`；其中列出的阶段用自己的种子代替 `TRAIN_SEED`）；`SMOKE_STEPS`（`SMOKE_TEST=1` 时每个阶段的训练步数，默认 20）。

### 并行作业

`bash train.sh <group>` 运行 `tools/stages.py` 中 `GROUPS` 的一组，作为单独的单卡作业，共用同一个 `$WORK`，并且要在它依赖的组完成之后（否则拒绝启动）；`final` 还会组装 `$OUT/main`。每个阶段读到的输入和单个作业时相同，所以结果与怎样拆分无关。

| 组 | 在这些组之后开始 | 阶段 | 用时（1 块 NVIDIA GB200） |
|---|---|---|---|
| `caches` | – | 特征缓存和原始序列缓存 | 1 分钟 |
| `pretrain_a` | caches | 宽度 32 和 96 的预训练和有监督拟合 | 1.5 小时 |
| `pretrain_b` | caches | 宽度 144 和 192 的同样步骤 | 2.5 小时 |
| `round1` | caches | 前几轮标签，到第三组伪标签为止 | 1.3 小时 |
| `round2` | caches, pretrain_a, round1 | 第四到第六组伪标签及其网络 | 2.2 小时 |
| `round3` | caches, pretrain_a, round1, round2 | transformer 网络、图平滑后的标签、第十一组标签 | 1.7 小时 |
| `graph_branch` | caches, round2, round3 | 混合模型、第二轮图平滑、第十三组标签 | 58 分钟 |
| `width192_branch` | pretrain_b, round3 | 宽度 192 的网络 | 53 分钟 |
| `width144_branch` | caches, pretrain_b, round3 | 宽度 144 的网络 | 1.0 小时 |
| `final` | caches, graph_branch, width192_branch, width144_branch | 最后的网络、第十四组标签、组装 | 1.5 小时 |

## 时间和显存（NVIDIA GB200，每个作业一块 GPU）

| | |
|---|---|
| GPU 小时总计（全部 71 个阶段） | 13.5 |
| 十个组作为并行作业时的墙钟时间（最长链：caches → pretrain_a → round2 → round3 → width144_branch → final） | 7.9 小时 |
| 显存峰值 | PyTorch 分配 26.2 GiB / 保留 28.5 GiB（最大的阶段：宽度 144 和 192 的网络以及混合模型）；设备上最多 33 GiB |
| 磁盘（`$WORK`：缓存、伪标签、检查点） | 约 120 GB |

训练所得流程的测试 mIoU：0.4925（19 类；论文报告值 0.5013）。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-few) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
