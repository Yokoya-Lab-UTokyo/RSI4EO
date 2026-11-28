[English](README.md) | [简体中文](README_zh.md)

# OpenEarthMap 土地覆盖（六张有标注的图块）：从头训练

本训练方案在单块 GPU 上，用六张 1024x1024 的有标注图块、4,194 张无标注图块和公开的预训练骨干网络，训练 OpenEarthMap（8 个土地覆盖类别）最终的三模型分割集成，并组装推理包 `$OUT/main/`（入口 `run.sh <input_dir> <output_dir>`，每个 GeoTIFF 输出一张类别索引 PNG）。

> **运行环境**：在任务包 [`tasks/oem-few/`](../../tasks/oem-few) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 输入

| 内容 | 位置 |
|---|---|
| 六张有标注的图块（每个大洲一张；合起来包含全部八个类别） | `/app/data/train/{images,labels}` |
| 4,194 张无标注图块 | `/app/data/unlabeled/images` |
| DINOv2 ViT-L、DINOv3 ViT-L/16 SAT-493M | `/opt/checkpoints/hf/` |
| ImageNet ResNet-34 和 ResNet-101 | `/opt/checkpoints/torch/hub/checkpoints/` |

## 运行

```bash
RECIPE=$PWD WORK=/path/to/scratch OUT=/path/to/output CUDA_VISIBLE_DEVICES=0 bash train.sh
# quick end-to-end check of the chain (two steps per training run, eight tiles per labelling pass):
SMOKE_TEST=1 RECIPE=$PWD WORK=... OUT=... bash train.sh
```

每次训练都有自己的固定随机种子（`train.sh` 中的 `--seed`）；cuDNN 以确定性模式运行。用同一个 `WORK` 重新启动 `train.sh` 时，已完成的步骤会被跳过。

## 方法

共八轮自训练。每一轮由一个固定的教师集成模型为无标注数据打伪标签（多种大小和尺度的滑动窗口、翻转/旋转、可选的整图视图和按类别的权重；`configs/teacher_round*.json`）；置信度低于阈值的像素被忽略。从第 6 轮起还会保存教师模型的概率，学生模型在此基础上加入蒸馏损失。学生模型混合使用有标注的裁剪块（按类别均衡）和带伪标签的裁剪块，保留权重的指数滑动平均，并在部分训练中用自己的平均模型在线修正伪标签。

| 代码 | 作用 |
|---|---|
| `code/train_dino.py` | 一次训练（骨干网络：DINOv2、DINOv3、DINOv2 + DINOv3、ResNet-101、带整图上下文的 DINOv2；解码器：稠密解码器、像素解码器） |
| `code/infer.py` | 滑动窗口集成预测；也用于写出伪标签 |
| `code/index_pseudo.py` | 统计一组伪标签中每张图块的类别计数（用于按类别均衡采样） |
| `code/merge_lora.py` | 在全量微调之前把低秩适配器合并进编码器 |
| `tools/color_stats.py` | 无标注图块的颜色统计（用于风格增强） |
| `tools/combine_encoders.py`、`tools/scene_init.py` | 由已训练模型构建的初始化 |

三个最终模型的训练链（括号中为所取快照的步数）：

- `model_r7_fast_soft`（2000）：d2_frozen → d2_st_lora → merged → d2_r2_full → d2_r3_full → d2_r3_online（5000）→ d2_r4_full → d2_r5_rate → d2_r6_distill → model_r7_fast_soft
- `model_r8_1`（1500，像素解码器，冻结的编码器）：… d2_r5_rate → d2_r5_pixel → pixel_r6_distill → model_r7_2（250）→ model_r8_1
- `model_r8_2`（1000，整图上下文）：… d2_r4_full → d2_r4_scene → d2_r5_scene → d2_r5_scene_native → scene_r6_static（+ d2_r5_rate 的编码器）→ scene_r6_joint → model_r7_4 → model_r8_2

DINOv3、ResNet-101 和双骨干网络的训练不进入最终集成，但会充当教师模型（第 3、4、6 轮）并用作初始化，因此也要训练。

每次训练在后续步骤要读取的最后一个快照之后停止；学习率调度只取决于 `--iters`，因此这些快照与跑完全部迭代时相同。后续步骤不读取的快照会被删除。

## 推理包

`infer/`：`run.sh`、`infer.py`、`oem_model.py`、`oem_data.py`、`refine.py`、`inference.json`（三个模型 x 五种视图：504 和 756 像素的窗口、1.5x 和 2x 放大、整图），以及 `weights/model_r8_2_s1000.pt`、`weights/model_r8_1_s1500.pt`、`weights/model_r7_fast_soft_s2000.pt`。

## 用时和显存（一块 GB200 GPU）

| 轮次 | 打伪标签（分钟） | 训练（分钟） |
|---|---|---|
| 0（颜色统计、前两个学生模型） | – | 2 |
| 1 | 7 | 9 |
| 2 | 30 | 31 |
| 3 | 56 | 57 |
| 4 | 32 | 46 |
| 5 | 32 | 26 |
| 6 | 161 | 14 |
| 7 | 122 | 17 |
| 8 | 62 | 9 |

共 11.9 GPU 小时（打伪标签 8.4 小时，训练 3.5 小时）。显存峰值：训练时 68 GB，打伪标签时 78 GB。打伪标签时会把无标注图块分成若干分片（`code/infer.py` 的 `--shard k --shards n`），因此可以同时在多块 GPU 上运行。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-few) 上，沿用 OpenEarthMap 数据的许可，以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
