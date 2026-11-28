[English](README.md) | [简体中文](README_zh.md)

# LaSeRS 推理分割（全部训练标注）：训练代码

在 LaSeRS 训练集上逐阶段训练 LaSeRS 分割流程中所有需要学习的组件（Qwen3-VL LoRA 定位器、类别分割器、SAM 2.1 解码器、裁剪块分类器和查询路由器），并在 `$OUT/main` 中组装推理流程。

> **运行环境**：在任务包 [`tasks/lasers-full/`](../../tasks/lasers-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 数据和基础模型

* LaSeRS 训练集，放在 `/app/data/train`（建立该路径或符号链接）：`images/`、`queries.json`（23,939 条查询）、`annotations.json`（每条查询按顺序给出目标类别及其框）和 `labels/<id>_<k>.png`（每条查询的第 k 个目标掩膜）。
* 基础模型放在 `/opt/checkpoints/hf/<name>`：[`Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[`Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)、[`sam2.1-hiera-large`](https://huggingface.co/facebook/sam2.1-hiera-large)、[`dinov3-vitl16-pretrain-sat493m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)、[`dinov2-large`](https://huggingface.co/facebook/dinov2-large)；分割器的细节分支使用 torchvision 的 ImageNet ResNet-18 权重（`IMAGENET1K_V1`，在 torch 缓存中）。

依赖：带 CUDA 的 PyTorch、torchvision、支持 Qwen3-VL 和 SAM 2 的 `transformers`、`peft`、scikit-learn、joblib、OpenCV、Pillow。

## 运行

```
OUT=/path/out WORK=/path/work bash train.sh        # all stages on one GPU, then builds $OUT/main
SMOKE_TEST=1 OUT=... WORK=... bash train.sh        # every stage for a few batches, to check the chain
$OUT/main/run.sh <input_dir> <output_dir>          # inference
```

各阶段在 `/app/methods/main` 中运行，它必须就是 `$WORK/main`（例如用符号链接）；阶段的输出写到 `/app/methods/main/artifacts`。完成的阶段记录在 `$WORK/done/<stage>`，重新启动 `train.sh` 时会被跳过。

## 阶段

`configs/stages.tsv` 列出 22 个阶段及各自完整的命令行；`train.sh` 对每个阶段都有说明。每个阶段通过 `tools/stage_run.py` 运行自己的脚本（`stages/<stage>/*.py`），它为 Python、NumPy 和 PyTorch 设定固定随机种子，开启确定性 cuDNN，并执行该阶段的停止规则；每个训练脚本也设定自己的固定随机种子。

* `01_prepare`、`01b_repair_boxes`：生成派生的训练记录和一个由 500 个图像组构成的本地留出集（固定随机种子）；记录中格式错误的框替换为标注掩膜的外接框。
* 类别分割器（`02`、`16`）：DINOv3-SAT ViT-L/16 编码器加 ResNet-18 细节分支，768 px；`02` 每步用 3 x 8 张图像训练（单卡上做梯度累积），保留在本地留出集上得分最高的 epoch；`16` 在全部训练查询上继续训练。
* Qwen3-VL 定位器（4B 为 `03`、`04`、`07`、`10`、`13`、`20`；8B 为 `06`、`08`、`11`、`17`）：LoRA 微调，让模型以 JSON 按顺序返回所要求的类别及其框，先在 768 px 下训练，再在 1024 px 下配合图像放大和先输出类别的格式训练；8B 这条链还以较低的学习率微调视觉塔；每条链的最后一个阶段使用全部训练查询。
* SAM 2.1（`05`、`09`、`15`）：先训练带类别嵌入的解码器，再同时微调图像编码器；`18`、`19`：以分割器的掩膜作为先验提示的 SAM 解码器。
* 裁剪块分类器（`12`、`14`）：区分飞机、船舶和车辆细分类型的 DINOv2-L 分类器。
* `21_query_kind`：TF-IDF + 逻辑回归路由器，区分显式查询和隐式查询。

## 并行运行各阶段

`configs/parts.json` 把各阶段分成若干部分，每个部分作为单独的单卡作业运行，共用 `WORK`（和 `/app/methods/main`）；一个部分在其 `after` 列表中的部分都完成后开始：

```
TRAIN_STAGE=<part> OUT=... WORK=... bash train.sh      # one part
TRAIN_STAGE=assemble OUT=... WORK=... bash train.sh    # after all parts: build $OUT/main
```

| 部分 | 前置部分 | 阶段数 | 实测用时（单卡） | 显存峰值 |
|---|---|---|---|---|
| `prep` | | 2 | 22 秒 | |
| `seg` | `prep` | 2 | 2.5 小时 | 31 GB |
| `sam` | `prep` | 3 | 1.3 小时 | 48 GB |
| `qwen4` | `prep` | 6 | 5.2 小时 | 104 GB |
| `qwen8` | `prep` | 4 | 3.6 小时 | 134 GB |
| `crop` | `prep` | 3 | 0.2 小时 | 19 GB |
| `prior` | `seg`、`sam` | 2 | 0.3 小时 | 7 GB |

用时和显存在一块 NVIDIA GB200（186 GB）上测得；显存每 5 分钟采样一次，因此较短的部分可能报得偏低。

在显存小于 100 GiB 的 GPU 上（例如 80 GB 的 H100），第 03、04、07、08、11 阶段会自动打开梯度检查点，以便放进显存；这不改变计算结果（确定性模式下逐步损失完全相同），但这几个阶段的用时会增加约 50–80%。设置 `GRAD_CHECKPOINT=1` 或 `GRAD_CHECKPOINT=0` 可以强制打开或关闭。

在单卡上依次运行时，所有部分共需约 13.1 GPU 小时（47,170 秒）。每个部分各用一块 GPU 时，墙钟时间由最长的链决定（`prep` 之后接 `qwen4`，约 5.2 小时）。

## 结果

| | gIoU（测试集：1,070 张图像上的 1,158 条查询） |
|---|---|
| 用本代码训练的流程 | 0.7967 |
| 论文报告值 | 0.7868 |

测试集上的单卡推理：约 2.3 小时（8,104 秒），显存峰值约 44 GB（在 80 条训练查询上测得）（一块 NVIDIA GB200）。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lasers-full) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
