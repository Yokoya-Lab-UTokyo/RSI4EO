[English](README.md) | [简体中文](README_zh.md)

# 用 14 对有标注的图像对做 BRIGHT 建筑损毁评估：从头训练

`train.sh` 在**一块 GPU** 上，用 14 对有标注的光学/SAR 图像对、2,904 对无标注的图像对和公开的预训练骨干网络，训练最终 BRIGHT 损毁制图流程（背景、完好、受损、损毁）中的三个网络，并组装推理包 `$OUT/main/`（入口 `run.sh <input_dir> <output_dir>`）。

> **运行环境**：在任务包 [`tasks/bright-few/`](../../tasks/bright-few) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 输入

| 内容 | 位置 |
|---|---|
| 14 对有标注的图像对，2,904 对无标注的图像对 | `/app/data/train`、`/app/data/unlabeled` |
| DINOv3 ViT-L/16 SAT-493M、DINOv2 ViT-L | `/opt/checkpoints/hf/` |
| ImageNet 预训练的 ResNet-18/34、Swin-T | `/opt/checkpoints/` |
| 可写的缓存（无标注数据数组和每一轮的概率数组，各 12 GB） | `/app/cache/` |

## 运行

```bash
RECIPE=$PWD WORK=/path/to/scratch OUT=/path/to/output CUDA_VISIBLE_DEVICES=0 bash train.sh
# quick end-to-end check of the chain (two steps per run, eight pairs per labelling pass,
# cached probabilities replaced by one-hot maps of the labelled pairs):
SMOKE_TEST=1 RECIPE=$PWD WORK=... OUT=... bash train.sh
```

每个脚本都有各自固定的随机种子，并设置 `cudnn.deterministic=True`；各次训练之间的差别见“不同次训练之间的差异”一节。用同一个 `WORK` 再次启动 `train.sh` 时，已完成的步骤会被跳过。

## 方法

- **稠密预测的学生模型**（`code/train_semi.py`）：冻结的 DINOv3 ViT-L/16 SAT-493M 光学特征，训练的光学 ResNet-18 和 SAR 编码器（ResNet，后来换成 Swin-T），以及学习得到的多尺度损毁解码器。每一轮在有标注的图像对和该轮教师模型给出的概率上训练（置信度阈值；后几轮使用建筑/损毁的层级目标）。
- **定位器**（`code/train_localizer.py`）：基于 DINOv2 的光学建筑检测器，在第 2 轮训练一次，之后每一轮的教师模型都复用它。
- **建筑级分类器**（`code/train_objects.py`）：在每个预测出的建筑及其周边范围内，对成对的光学/SAR DINOv2 特征和 CNN 特征做池化。它的 SAR transformer 是一份 DINOv2 的拷贝，在无标注的图像对上与光学的那一份对齐（`code/pretrain_dino_sar.py`，6,000 步）；最终权重是三次训练的平均（0.25 / 0.25 / 0.5）。
- **教师模型**（`configs/teacher_round1..10.json`、`code/predict_advanced.py`）：集成，带翻转和旋转、可选的多尺度、类别权重，用定位器判断是否有建筑，用建筑级分类器判断损毁等级。

最初的几次自训练（第 1 轮和第 2 轮）使用开发它们时的代码版本，在 `stages/semi_*/` 中；其余全部使用 `code/`。各次训练在后续步骤会读取的最后一个快照之后停止；学习率调度只取决于 `--iters` / `--schedule-iters`，所以前面的步不受影响。

## 推理包

`infer/`：`run.sh`、`predict_advanced.py`、`advanced_data.py`、`advanced_model.py`、`object_model.py`、`expected_sar.py`、`pipeline.json`，以及 `weights/semi_v3_context_v10_500.pt`、`weights/localizer_v2_6000.pt`、`weights/objects_v2_swa_final.pt`。

## 不同次训练之间的差异

GPU 上的训练不是逐位确定性的。整个流程从 14 对有标注的图像对出发，跑十轮自训练，会放大微小的数值差异，所以按这套流程重新训练，分数可能会有一定差别，主要体现在建筑被分到三个损毁等级的方式上。

## 时间和显存（一块 GB200 GPU）

| 部分 | 小时 |
|---|---|
| 训练 | 3.9 |
| 生成伪标签的推理（在无标注的图像对上跑十轮） | 5.6 |
| 缓存、统计量、权重平均 | 0.1 |

总计 9.6 GPU 小时；显存峰值 23 GB。生成伪标签的推理可以分到多块 GPU 上（`code/predict_advanced.py` 的 `--rank r --world n`；每个图像对独立预测）。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-few) 上，沿用 BRIGHT 数据的许可，以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
