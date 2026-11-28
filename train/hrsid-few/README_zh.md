[English](README.md) | [简体中文](README_zh.md)

# HRSID 舰船实例分割（36 张有标注图像）：训练

SAR 图像中的舰船检测和实例分割（HRSID：从 Sentinel-1B、TerraSAR-X 和 TanDEM-X 场景中切出的 800 x 800 像素切片，每像素 0.5-3 m，8 位 JPEG，三个通道都是 SAR 强度）。训练数据：36 张有标注的图像（109 艘船）和 3,054 张无标注图像组成的数据池。评分：单一类别 `ship` 的 COCO mask AP（IoU 0.50:0.95）。

> **运行环境**：在任务包 [`tasks/hrsid-few/`](../../tasks/hrsid-few) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

`train.sh` 在一块 GPU 上，用 36 张有标注的训练图像、无标注数据和 ImageNet / DINOv2 / DINOv3-SAT 预训练编码器，经过五轮自训练训练出模型的 17 个网络，并在 `$OUT/main` 中组装推理流程（代码 + 17 个权重文件）。之后 `$OUT/main/run.sh INPUT_DIR OUTPUT_DIR` 会为每张图像写出一个实例 JSON 文件。

## 运行

```bash
WORK=/path/to/scratch OUT=/path/to/out bash train.sh [GROUP]   # GROUP from $1 or TRAIN_STAGE, default all
SMOKE_TEST=1 ... bash train.sh [GROUP]   # every training run for SMOKE_TEST_STEPS (300) steps,
                                         # teachers on SMOKE_TEST_IMAGES (8) unannotated images
```

输入：`/app/data/train/{images,annotations.json}`（36 张有标注的图像和 COCO 实例文件）、`/app/data/unlabeled/images`（无标注数据）以及 `/opt/checkpoints` 下的预训练编码器（torchvision ResNet-18/34/50/101、`hf/dinov2-large`、`hf/dinov3-vitl16-pretrain-sat493m`；来源见模型卡）。训练文件名的形式为 `<scene>_<a>_<b>_<c>_<d>.jpg`：先是来源场景，然后是切片在该场景中所取的两段像素范围。

所有中间文件都在 `$WORK/run`（`SMOKE_TEST=1` 时为 `$WORK/smoke`）中：`weights/`、`experiments/`（教师模型的输出）、`pseudo_round*/`（伪掩码）、`logs/<stage>.log`、`logs/seconds.tsv`（每个阶段的耗时）和 `done/`（阶段标记；再次运行脚本时会跳过已完成的阶段）。

### 分组

51 个阶段组成十个分组，可以在同一个 `WORK` 上作为独立的单卡作业运行。每个分组先检查它要读取的其他分组的阶段是否都已完成（否则以退出码 3 结束）。每次训练使用一块 GPU 和固定的随机种子，因此结果与各分组如何调度无关。

| 分组 | 阶段 | 前置 |
|---|---|---|
| `prep` | 第 0 轮和第 1 轮的教师模型（12 个阶段） | — |
| `dino1` | `det_dino`、`det_dino_pseudo_ft` | prep |
| `det1` | `det_pseudo1`、`refine_pseudo1`、`average_r1`、`refine_r18_iou` | prep |
| `seg1` | `seg_pseudo_recall`、`center_pseudo`、`refine_r34_iou` | prep |
| `round2` | `teacher2`、`r2_build`、第 2 轮的细化器、质量模型和边界模型、3 个 `trainpred_*` | dino1、det1、seg1 |
| `round3` | `teacher3`、`r3_build`、`r3_precision_build`、`seg_precision3`、`det_dino_precision3` | dino1、det1、seg1 |
| `det2` | `det_pseudo2`、`det_dino2_pseudo2` | det1、round2 |
| `round4` | `teacher4`、`r4_build`、`boundary_dino2_round4` | round2 |
| `teacher5` | `teacher5`、`r5_build` | round3、round4 |
| `final` | 第 5 轮的学生模型、`quality_dino2_3`、组装 | teacher5、det2 |

## 流程

每一项是 `train.sh` 中的一个 `stage`，按执行顺序排列。

| 轮次 | 阶段 | 产出 |
|---|---|---|
| 0 | `seg_r34`、`det_r50`、`seg_r34_native`、`refine` | U-Net（ResNet-34）、Mask R-CNN（ResNet-50）、裁块细化器，都在有标注的图像上训练 |
| 1 教师模型 | `r1_predict_seg`、`r1_predict_det`、`r1_post_refine`、`r1_build_pseudo`、`r1_build_pseudo_recall`、`r1_add_ignore` | `pseudo_round1`、`pseudo_round1_recall`、`pseudo_round1_recall_ignore` |
| 1 学生模型 | `det_dino`（双分支 ResNet-50 + DINOv3 检测器，由 `tools/make_dino_init.py` 从 `det_r50_s5000` 初始化）、`det_pseudo1`、`refine_pseudo1`、`seg_pseudo_recall`、`det_dino_pseudo_ft`、`center_pseudo`、`refine_r34_iou`、`average_r1`（检查点平均）、`refine_r18_iou` | 检测器、细化器、中心点模型 |
| 2 | `teacher2`、`r2_build`、`det_pseudo2`、`refine_r34_soft2`、`refine_dino2`、`quality_native`、`boundary_r18`、`refine_dino2natural`、`det_dino2_pseudo2` | `pseudo_round2[_known]`、DINO 细化器、掩码质量模型和边界模型 |
| 3 | `teacher3`、`r3_build`、`r3_precision_build`、`seg_precision3`、`det_dino_precision3`、`quality_dino2_3` | `pseudo_round3_precision[_raw]` 和学生模型 |
| 4 | `teacher4`、`r4_build`、`boundary_dino2_round4` | `pseudo_round4_known`、DINOv2 边界模型 |
| 5 | `teacher5`、`r5_build`、`det_round5`、`det_dino_round5`、`refine_dino2_round5`、`refine_r34_round5`、`refine_dino_round5`、`seg_round5`、`boundary_dino_round5` | 最终的学生模型 |
| — | `trainpred_*`（5 个阶段，穿插在上面各轮中） | 在 36 张有标注图像上的预测；边界模型和掩码质量模型把它们作为额外的掩码形状读入 |

在 `r*_build` 阶段，相互重叠的无标注图块的伪掩码会被融合，标签也会传播到与有标注图块重叠的无标注图块上。

教师模型的选项在 `configs/teacher{3,4,5}_config.json` 中；推理选项在 `configs/config.json`（三成员集成，成员权重 1.0 / 0.875 / 0.658，支持度 0.2，质量权重 0.25）和 `configs/validated_final.json`（三个成员流程，复制到 `main/profiles/`）中。检查点步数、阈值和集成权重都是这些文件和 `train.sh` 中的固定值。

## 模块版本

不同阶段使用共享模块的不同版本。`configs/stage_code.tsv` 为每个阶段列出它导入的每个本地模块的版本（`module=<revision id>`）；这些文件在 `history/<module>/<revision id>.py`，它们的 SHA-256 在 `history/SHA256.tsv`。`train.sh` 把某个阶段所用的版本按模块名复制到 `$WORK/<mode>/code/<stage>/`，再从那里运行入口脚本。`infer/` 是复制到 `$OUT/main` 的推理代码。

## 确定性

* 权重初始化和数据采样的随机种子：每个训练脚本用自己的随机种子为 Python、NumPy 和 PyTorch 设种（`train_det` 12、`train_seg` 42、`train_refine` 35、`train_center` 97、`train_boundary` 103、`train_quality` 139，或 `train.sh` 中给定的 `--seed`）；`tools/run_seeded.py` 还会在脚本启动前用 `TRAIN_SEED`（20261124）为它们设种；DataLoader worker 的随机种子由 PyTorch 生成器派生。`PYTHONHASHSEED=0`。
* `CUDNN_DETERMINISTIC=1`（默认）：`cudnn.deterministic=True`、`cudnn.benchmark=False`。`DETERMINISTIC_ALGOS=1`（默认 0）：`torch.use_deterministic_algorithms(True, warn_only=True)`；它会让检测器的训练慢约十倍。
* 教师模型 3-5 把无标注数据分成四个分片处理（`--shard i --shards 4`），在 GPU 上依次运行。每次训练的时长上限为 4 小时（`TRAIN_TIME_CAP`）。

## 时间和显存（每个分组一块 GB200 GPU）

| 分组 | 小时 |
|---|---|
| `prep` | 0.8 |
| `dino1` | 0.9 |
| `det1` | 0.8 |
| `seg1` | 0.6 |
| `round2` | 0.9 |
| `round3` | 1.6 |
| `det2` | 1.0 |
| `round4` | 1.8 |
| `teacher5` | 2.6 |
| `final` | 1.6 |

训练共 12.6 GPU 小时；各分组作为并行作业运行时，最长的链约需 8.6 h。单个训练作业的显存峰值：32 GB。在 1,962 张测试图像上推理，单卡另需 5.9 h。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-few) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
