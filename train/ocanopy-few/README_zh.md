[English](README.md) | [简体中文](README_zh.md)

# Open-Canopy 冠层高度（1,000 个有标注的图块）：训练

`train.sh` 在**一块 GPU** 上训练最终的六网络高度回归集成所依赖的全部网络，生成半监督训练用的两套伪标签，并在 `$OUT/main` 中组装推理包（`run.sh`、推理代码、`inference.json`、六个权重文件）。输入是 SPOT 6-7 的四波段图块（红、绿、蓝、近红外，1.5 m）；输出是以分米为单位的 uint16 高度图。

> **运行环境**：在任务包 [`tasks/ocanopy-few/`](../../tasks/ocanopy-few) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh      # all stages, in order
# -> $OUT/main/run.sh <input_dir> <output_dir>
```

## 输入

路径在代码中是固定的：

| 路径 | 内容 | 来源 |
|---|---|---|
| `/app/data/train/images/<id>.tif` | 66,339 个训练图块，667 x 667 像素（1 km x 1 km），4 波段 `uint8` | Open-Canopy 训练集 |
| `/app/data/train/heights/<id>.png` | 其中 1,000 个图块的高度图，16 位，单位分米 | Open-Canopy（LiDAR HD） |
| `/app/data/train/masks/<id>.png` | 每张高度图中计分的像素（8 位，1 = 计分） | Open-Canopy |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/` | DINOv3 ViT-L/16，SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth` | ResNet-34，ImageNet | torchvision |

没有高度图的图块只用于生成伪标签。Open-Canopy：<https://huggingface.co/datasets/AI4Forest/Open-Canopy>（<https://arxiv.org/abs/2407.09392>）。

软件：Python 3、带 CUDA 的 PyTorch、torchvision、支持 DINOv3 的 `transformers`、rasterio、OpenCV、NumPy。

## 模型

`CanopyDINO`（`src/canopy_model.py`）：DINOv3 ViT-L/16（训练最后 12 个 block；可选的 NIR patch embedding、可选的 CLS token 上下文调制、可选的 2-4 倍输入上采样），加上一个作用于全部四个波段的 ResNet-34 细节分支和一个全分辨率回归头。训练（`src/train_canopy.py`）：以米为单位的掩膜 L1 损失，AdamW（weight decay 0.02），先 warm-up 再余弦衰减到 10 %，bf16 autocast，EMA 0.995（评估和保存的是 EMA 权重），随机裁剪，几何增强用 D4 或不用。半监督训练额外加入伪标签裁剪块，按教师模型之间的分歧加权（`src/canopy_pseudo_data.py`）。

从有标注的图块中按高度分层抽出 100 个图块作为留出集（先 `tile_stats.py`，再 `prepare_data.py`，随机种子 2026：按平均高度的每个十分位各取 10 个图块）；其余 900 个图块训练第一轮网络，全部 1,000 个图块训练最终网络。留出集只用来输出日志；检查点取在固定的步数上。

最终流程以固定权重对 F2-F7 取平均，其中两个网络用两种窗口大小（`infer/inference.json`）；`infer/run.sh` 把测试图块分到可见的各块 GPU 上。

## 阶段

`init`（表中的“起点”）是一次训练开始时的检查点；`kept`（表中的“保留步”）是保留下来的检查点步数，写为 `weights/<run>_s<step>.pt`；一次训练在最后一个保留步之后停止，而它的学习率调度覆盖完整的迭代次数。

| # | 训练 | 图块 | 起点 | 迭代数 | 保留步 | 随机种子 |
|---|---|---|---|---|---|---|
| 1 | `dino12` | 900 | 预训练 | 6,000 | 5,500 | 42 |
| 2 | `dino12hybrid` | 900 | 预训练 | 8,000 | 6,500 | 44 |
| 3 | `dino12_fullres` | 900 | 1 @5,500 | 12,000 | 6,000 | 142 |
| 4 | `dino_nir` | 900 | 3 @6,000 | 8,000 | 5,000 | 144 |
| 5 | `dino_wide` | 900 | 预训练 | 10,000 | 8,000 | 304 |
| 6 | `dino_context` | 900 | 5 @8,000 | 6,000 | 2,000 | 405 |
| 7 | `dino_up2` | 900 | 2 @6,500 | 10,000 | 7,000、9,000 | 401 |
| 8 | `dino_up3` | 900 | 7 @7,000 | 12,000 | 5,000 | 406 |
| 9 | `up2_orientation` | 900 | 7 @9,000 | 6,000 | 3,000 | 411 |
| 10 | `up2_context` | 900 | 6 @2,000 | 10,000 | 7,000 | 413 |
| 11 | `up3_orientation` | 900 | 8 @5,000 | 5,000 | 1,000、4,000 | 419 |
| 12 | `up2_nir` | 900 | 9 @3,000 | 7,000 | 3,000 | 421 |
| 13 | `up4_orientation` | 900 | 11 @4,000 | 6,000 | 6,000 | 425 |
| P3 | `pseudo_v3` | 全部无标注数据 | 教师模型：9、10、6、4（`configs/teacher_v3.json`） | - | - | - |
| 14 | `semi_v3wide` | 900 + P3 | 10 @7,000 | 10,000 | 7,000 | 424 |
| 15 | `semi_v3nir` | 900 + P3 | 12 @3,000 | 12,000 | 11,000、12,000 | 427 |
| P4 | `pseudo_v4_16k` | 16,384 个无标注图块（随机种子 2027） | 教师模型：14、15 @11,000、11 @4,000、6（`configs/teacher_v4_compact.json`） | - | - | - |
| 16 | `semi_v4` | 900 + P4 | 14 @7,000 | 8,000 | 2,000 | 439 |
| F1 | `final_up2` | 1,000 | 7 @9,000 | 6,000 | 最后一步 | 408 |
| F2 | `final_orientation` | 1,000 | F1 | 3,000 | 最后一步 | 417 |
| F3 | `final_context` | 1,000 | 6 @2,000 | 6,000 | 最后一步 | 409 |
| F4 | `final_up3` | 1,000 | 11 @1,000 | 4,000 | 最后一步 | 422 |
| F5 | `final_up4` | 1,000 | 13 @6,000 | 4,000 | 最后一步 | 433 |
| F6 | `final_semi_v3nir` | 1,000 + P3 | 15 @12,000 | 4,000 | 最后一步 | 434 |
| F7 | `final_semi_v4` | 1,000 + P4 | 16 @2,000 | 4,000 | 最后一步 | 444 |

其余所有超参数（batch、裁剪大小、宽度、学习率、输入缩放、评估窗口、伪标签加权）都按每次训练分别写在 `train.sh` 中。P3 由 `src/generate_pseudo_v3teacher.py` 生成（以不加权的教师模型离散度作为不确定性），P4 由 `src/generate_pseudo.py` 生成（加权的离散度）。每个图块的伪标签只取决于这个图块本身。

## 随机种子和确定性

每次训练用上表中的随机种子设置 Python、NumPy 和 PyTorch（CPU 和 CUDA）的随机种子，每个训练裁剪块都从以（随机种子，样本序号）为种子的生成器中抽取；数据加载器使用设了种子的生成器。`TRAIN_SEED`（默认 20261124）是伪标签生成器的随机种子。`PYTHONHASHSEED=0`。cuDNN 以确定性模式运行（`CANOPY_CUDNN_DETERMINISTIC=0` 恢复自动调优的 kernel）。有些 GPU kernel 不是确定性的，所以重复训练得到的权重很接近，但不是逐位相同。

## 用法

```
OUT=/path/to/out WORK=/path/to/scratch bash train.sh                 # everything, one job
SMOKE_TEST=1 OUT=... WORK=... bash train.sh                           # short end-to-end test
TRAIN_STAGES="dino12 dino12_fullres" OUT=... WORK=... bash train.sh   # only these stages
bash $OUT/main/run.sh <input_dir_with_tifs> <output_dir>               # inference
```

`SMOKE_TEST=1` 让每次训练只跑 `SMOKE_STEPS` 个更新步（默认 20），每套伪标签只标注 `SMOKE_PSEUDO_TILES` 个图块（默认 16），并在 8 个留出图块上评估。

`train.sh` 会跳过在 `$WORK` 中已有完成标记（`weights/<run>.done`、`<pseudo set>.done`、`data.done`）的阶段，所以中断后用同一个 `WORK` 再调用一次即可接着跑；中断的伪标签阶段会从尚未写出的图块继续。在一套伪标签被标记为完成之前，`train.sh` 会检查每个选中的无标注图块都有高度图和不确定性图。

## 并行作业

阶段之间的依赖图有相互独立的分支，所以同样的结果可以由共用一个 `$WORK`（和 `$OUT`）的多个单卡作业得到：`train.sh SEGMENT`（或 `TRAIN_STAGE=SEGMENT`）运行下表中的一段。等“前置”一栏中的各段完成后，把每一段作为一个单卡作业启动（例如用调度系统的作业依赖）；每个网络仍在一块 GPU 上用相同的随机种子训练，所以结果和单个顺序作业相同。伪标签集被分成若干分片（`p3_*`、`p4_*`）；其后处理整套数据的阶段（`p3_all`；`semi_v4` 开头的 `pseudo_v4_16k`）会补齐缺失的图块，并把这套伪标签标记为完成。同时运行的各段从不写同一个文件（训练代码由 `data` 拷贝一次），只有 `assemble` 写 `$OUT/main`，它最后运行。

时间是在每个作业一块 NVIDIA GB200、cuDNN 确定性模式下测得的；显存是该段的显存峰值（每 5 分钟采样一次）。

| 段 | 阶段 | 前置 | 时间 | 显存峰值 |
|---|---|---|---|---|
| `data` | data | - | < 1 min | - |
| `nir` | dino12、dino12_fullres、dino_nir | data | 25 min | 21 GB |
| `context` | dino_wide、dino_context、up2_context | data | 51 min | 35 GB |
| `up2` | dino12hybrid、dino_up2、up2_orientation | data | 50 min | 44 GB |
| `up2nir` | up2_nir | up2 | 10 min | 38 GB |
| `up3` | dino_up3、up3_orientation | up2 | 39 min | 44 GB |
| `final_a` | final_up2、final_orientation、final_context | context、up2 | 58 min | 44 GB |
| `final_b` | up4_orientation、final_up3、final_up4 | up3 | 62 min | 44 GB |
| `p3_0` ... `p3_3` | pseudo_v3，4 个分片中的 0-3 | nir、context、up2 | 各 29 min | 15 GB |
| `p3_all` | pseudo_v3（补齐整套） | p3_0-3 | 1 min | - |
| `semi_nir` | semi_v3nir | p3_all、up2nir | 59 min | 54 GB |
| `semi_wide` | semi_v3wide | p3_all | 43 min | 65 GB |
| `final_c` | final_semi_v3nir | semi_nir | 20 min | 54 GB |
| `p4_0` ... `p4_2` | pseudo_v4_16k，3 个分片中的 0-2 | up3、semi_nir、semi_wide | 各 21 min | 10 GB |
| `semi_v4` | pseudo_v4_16k（补齐）、semi_v4、final_semi_v4 | p4_0-2 | 30 min | 50 GB |
| `assemble` | 生成 `$OUT/main` | final_a、final_b、final_c、semi_v4 | < 1 min | - |

## 资源

- 训练：在 GB200 上总计约 10.4 GPU 小时（37,560 s）；作为单个顺序作业运行约 10.5 h。把上面各段作为并行的单卡作业运行，约 3.6 h 后推理包就绪。
- 显存峰值：最多约 65 GB（`semi_v3wide`）；多数训练需要 20-55 GB。
- `$WORK` 占用的磁盘：约 68 GB（标签缓存、约 25 个每个约 1.3 GB 的保留检查点，以及各套伪标签）。
- 在 13,675 个测试图块上推理：单卡约 2.1 h，显存峰值约 23 GB。
- 所得模型的测试分数：0.6597（`1 - MAE / 8`；MAE 2.722 m）。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-few) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
