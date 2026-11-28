[English](README.md) | [简体中文](README_zh.md)

# HRSID 船舶实例分割：单卡训练

用 HRSID 的训练标注和公开的预训练编码器，在单块 GPU 上以固定随机种子训练 HRSID 船舶实例分割流程（七个 Cascade Mask R-CNN 检测器、三个带提示的 U-Net 掩膜精修器和一个像素校正器）。训练得到的权重和推理代码另行发布（Hugging Face，`hrsid-full/`）。

> **运行环境**：在任务包 [`tasks/hrsid-full/`](../../tasks/hrsid-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 数据和基础模型

* HRSID 训练集：3,090 张图像（9,135 艘船），COCO 格式，应放在 `/app/data/train/annotations.json` 和 `/app/data/train/images/`。
* 预训练编码器，应放在 `/opt/checkpoints` 下：
  * `hf/dinov3-vitl16-pretrain-sat493m/`（Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m`）；
  * `hf/dinov2-large/`（Hugging Face `facebook/dinov2-large`）；
  * `torch/hub/checkpoints/resnet34-b627a593.pth`、`resnet50-11ad3fa6.pth`、`resnet101-cd907fc2.pth`（torchvision 的 ImageNet 权重）。
* detectron2 源码目录 `/opt/reference/detectron2`（用到其中的 `configs/Base-RCNN-FPN.yaml` 和 `tools/convert-torchvision-to-d2.py`）。

使用的软件：Python 3.12.3、PyTorch 2.14.1（CUDA 13.0）、torchvision 0.29.1、detectron2 0.6、transformers 5.19.0、segmentation-models-pytorch 0.5.0、pycocotools、OpenCV、NumPy。

## 运行

```
OUT=/path/to/out WORK=/path/to/work bash train.sh               # all stages in order
SMOKE_TEST=1 OUT=smoke-out WORK=smoke-work bash train.sh        # a few steps per stage, to test the chain
DRY_RUN=1 OUT=dry-out WORK=dry-work bash train.sh               # print the commands only
```

训练好的流程（`infer/` 中的推理代码加上 `configs/final_weights.txt` 列出的文件）写入 `$OUT/main/`，用 `bash $OUT/main/run.sh <images> <predictions>` 运行。`$WORK` 保存每个阶段的权重和日志，并在 `$WORK/done/` 中为每个完成的阶段留一个标记，因此中断的训练会从下一个阶段继续。

## 阶段

每个阶段用 `train.sh` 中写明的参数运行一个训练脚本。`configs/stage_code.tsv` 给出每个阶段所用训练代码的版本（文件在 `code_versions/<module>/<version>.py`，校验和在 `code_versions/SHA256.tsv`）；`configs/stage_deps.tsv` 列出每个阶段读取哪些阶段的输出。

1. `prep`：把 ResNet-50 权重转换为 detectron2 格式；按场景把训练图像划分为 `splits/train.json`（106 个场景）、`splits/val.json`（11 个场景，在精修器脚本中用于跟踪检查点）和 `splits/full.json`（全部图像）。
2. `r101_base`：写出 `configs/r101_strong.yaml`；转换 ResNet-101 权重。
3. `r50_split`：在训练场景上训练 ResNet-50 Cascade Mask R-CNN，批量 32，余弦调度按 10,000 步设定；保留第 2,000 步的权重和第 3,000 步的 EMA，训练在第 3,000 步后停止。
4. `hard_train_raw`：第 2,000 步的检测器在训练场景上的原始检测结果，用作第一个 ResNet-50 精修器的困难样本。
5. `r50_full`：从第 3,000 步的 EMA 出发，在全部图像上训练 ResNet-50 检测器（批量 24，6,000 步）。
6. 掩膜精修器（以框为提示的 U-Net，在每艘船周围的裁剪块上训练）：
   `refiner_split` → `refiner_aligned` → `refiner_native_split` → `refiner_native_context` → `refiner_dinov2_context` → `refiner_dinov2_context_full`；
   `refiner_r50_detail`（余弦调度按 8,000 步设定，在第 4,900 步停止）→ `refiner_r50_clean` → `refiner_r50_context` → `refiner_r50_context_full`；
   `refiner_r50_context` → `refiner_r101_context_split` → `refiner_r101_context_full`。
   从另一个阶段接着训练的阶段，从那个阶段的 `best.pth` 开始，即在 11 个跟踪场景上掩膜 IoU 最好的 EMA。
7. 像素校正器：`pixel_raw_context_split` → `pixel_raw_context_full`。
8. 在全部图像上训练的检测器，各自从 `r50_full` 或 ImageNet 权重开始：
   `sat_detector_fixed`（+ DINOv3-SAT）→ `sat_micro_full`（384 px 裁剪块；余弦调度按 8,000 步设定，保留第 4,000 步的 EMA，训练在此停止）；
   `dinov2_detector_full`（+ DINOv2）→ `dinov2_tiled_full`（512 px 裁剪块）；
   `r50_tiled_full`（512 px 裁剪块）→ `r50_micro_full`（384 px 裁剪块）；
   `grown_r101_full`（由 ResNet-50 检测器扩展为 ResNet-101）；`r101_full`（ResNet-101）。
9. `assemble`：把推理代码和最终权重复制到 `$OUT/main/`。

## 并行作业和实测用时

`train.sh` 可以接一个组名参数（可选），因此相互独立的部分可以作为共用同一个 `WORK` 的单卡作业分别运行（结果与串行运行相同）。下表的用时是每个组在一块 NVIDIA GB200 GPU 上测得的。

| 组 | 阶段 | 在哪些组之后运行 | 用时 | 显存峰值（nvidia-smi） |
|---|---|---|---|---|
| `base` | prep、r101_base、r50_split、hard_train_raw、r50_full | - | 6,136 秒（1.7 小时） | 43 GiB |
| `refine` | 掩膜精修器、像素校正器 | base | 12,185 秒（3.4 小时） | 23 GiB |
| `sat` | sat_detector_fixed、sat_micro_full | base | 9,992 秒（2.8 小时） | 64 GiB |
| `dinov2` | dinov2_detector_full、dinov2_tiled_full | base | 11,874 秒（3.3 小时） | 67 GiB |
| `r50` | r50_tiled_full、r50_micro_full、grown_r101_full、r101_full | base | 13,426 秒（3.7 小时） | 34 GiB |
| `assemble` | 构建 `$OUT/main` | refine、sat、dinov2、r50 | 10 秒 | - |

所有组合计：53,623 GPU 秒（14.9 GPU 小时）。分成六个作业运行时，最长的链是 `base` → `r50` → `assemble`，19,572 秒（5.4 小时）。使用批处理调度器时，按依赖关系串联各作业，例如在 PBS 上，中间四个组用 `qsub -W depend=afterok:<base job id> ...`，`assemble` 用 `afterok:<id>:<id>:<id>:<id>`。

## 随机种子

每个训练脚本接受一个随机种子，用于权重初始化和数据采样（`--seed` 参数，或脚本默认值：检测器 42，精修器 123，像素校正器 1731）。`tools/run_seeded.py` 启动每个脚本时为 Python、NumPy 和 PyTorch 设定固定的随机种子（`TRAIN_SEED`，默认 20261124），包括数据加载器中逐样本的随机数生成器，并设置 `cudnn.deterministic=True`、`cudnn.benchmark=False`（`CUDNN_DETERMINISTIC=0` 关闭 cuDNN 这部分设置）。部分 CUDA 内核（例如 ROIAlign 的反向传播）不是逐位确定的，因此重复训练的结果非常接近，但不是逐位一致。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
