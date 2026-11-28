[English](README.md) | [简体中文](README_zh.md)

# WHU-Stereo 视差（1,220 对有标注的图像对）：训练

`train.sh` 在**一块 GPU** 上训练最终流程所依赖的全部网络（六个立体匹配网络、两个逐对偏移网络和融合头，以及构建它们所需的中间网络和预测缓存），并在 `$OUT/main` 中组装推理包（`run.sh`、推理代码、`inference.json`、九个权重文件）。输入是高分七号（GaoFen-7）的核线立体像对（单波段 `uint16`，1024 x 1024）；输出是左图的 `float32` 视差图。

> **运行环境**：在任务包 [`tasks/whustereo-full/`](../../tasks/whustereo-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh      # all stages, in order (~35 GPU hours)
# -> $OUT/main/run.sh <input_dir> <output_dir>
```

## 输入

路径在代码中是固定的（工作目录是 `/app/methods/main`）：

| 路径 | 内容 | 来源 |
|---|---|---|
| `/app/data/train/inputs/left/<id>.tif`、`/app/data/train/inputs/right/<id>.tif` | 1,220 对训练图像对 | WHU-Stereo 训练集 |
| `/app/data/train/labels/<id>.tif` | 左图的视差（`float32`，没有参考值处为 -999） | WHU-Stereo |
| `/app/data/train/cities.json` | 训练图像对的 `{id: city}`；用于均衡采样和对留出集分层 | WHU-Stereo |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/` | DINOv3 ViT-L/16，SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/hf/dinov2-large/` | DINOv2 ViT-L/14 | Hugging Face `facebook/dinov2-large` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth`、`resnet34-b627a593.pth` | ResNet-18 / ResNet-34，ImageNet | torchvision |

WHU-Stereo："WHU-Stereo: A Challenging Benchmark for Stereo Matching of High-Resolution Satellite Images"，IEEE Transactions on Geoscience and Remote Sensing 61，2023，doi:10.1109/TGRS.2023.3245205。

软件：Python 3、带 CUDA 的 PyTorch、torchvision、支持 DINOv3 的 `transformers`、OpenCV、tifffile、NumPy。中间缓存（立体匹配网络在训练集上的预测，约 0.2 TB）写在 `/app/<name>` 下，保存在 `$WORK/app` 中。

## 目录结构

| 路径 | 内容 |
|---|---|
| `train.sh` | 所有阶段、它们的前置条件和并行作业的分组 |
| `src/runs.json` | 26 次数据并行训练：脚本、参数、随机种子、保留的检查点步数、步时钟 |
| `src/launch.py` | 在一块 GPU 上运行 `runs.json` 中的一项 |
| `src/ddp1.py` | 在一块 GPU 上执行为 `torchrun --nproc_per_node=4` 编写的脚本（见下文） |
| `src/versions/`、`src/versions.tsv`、`src/materialize.py` | 代码版本；每个阶段把它当时所用的代码版本放进工作目录 |
| `src/configs/` | 各阶段使用的推理和预测缓存配置 |
| `src/make_local_val.py`、`src/ck.py` | 留出集划分；检查点辅助函数 |
| `infer/` | 拷贝到 `$OUT/main` 的推理包 |

## 在一块 GPU 上训练

立体匹配网络和融合头是由为 4 卡数据并行训练编写的脚本训练的（`torchrun`，每卡 batch 为 `batch`）。`src/ddp1.py` 不加修改地在一块 GPU 上运行它们：每一步加载全部四个 rank 的样本（相同的 `DistributedSampler` 排列），按每卡的大小分成四个开启激活检查点的 micro-batch 运行，并且只用第一个 micro-batch 更新 BatchNorm 的 running statistics（与 DDP 由 rank 0 广播 buffer 的做法相同）。等效 batch、学习率和步数都与 4 卡设置相同。

有几个训练脚本使用基于时间的学习率调度和时间上限（`max_seconds`）。在训练脚本内部，`time.time()` 读取的是步时钟：一张记录每一步已用秒数的表（`runs.json` 中的 `clock`）。因此在任何硬件上调度和结束步都相同；因到达时间上限而结束的训练在 `stop_step` 结束。

后续阶段使用固定的检查点步数（`runs.json` 中的 `keep`，写为 `weights/<run>.s<step>.pt`）；如果后面的步从不被使用，一次训练会在最后一个保留步之后停止（`stop_after`）。从训练图像对中抽出 60 对作为留出集（`src/make_local_val.py`，按城市分层，NumPy 随机种子 2026）；它只用来输出日志，标为 `all_data` 的训练使用全部 1,220 对。

## 阶段和分组

43 个阶段及其前置条件列在 `train.sh` 中（`deps()`）。每个阶段完成后写出 `$WORK/done/<stage>.done`，该文件存在时跳过这个阶段。为了并行执行，这些阶段被分成 18 组外加 `assemble`；每组是一个单卡作业，在“前置”一栏中的各组完成后启动，所有作业共用同一个 `$WORK`：

```sh
TRAIN_STAGE=<group> bash train.sh     # or: bash train.sh <group>
bash train.sh assemble                # after all groups
```

在每组一块 NVIDIA GB200 上测得（显存峰值每 5 分钟采样一次）：

| 组 | 阶段 | 前置 | 时间（h） | 显存峰值（GB） |
|---|---|---|---|---|
| `prep` | `init`、`alignment`（逐对的标签对齐）、`dino_cache`、`dinov2_cache`（冻结的特征）、`classical_cache`（SGBM） | - | 0.17 | 1.8 |
| `cnn` | `stereo_a`（ResNet-18 立体匹配网络）、`calib_v1`（第一个偏移网络） | `prep` | 5.64 | 6.0 |
| `dino` | `stereo_dino`（ResNet-18 + DINOv3）、`dino_late` | `prep` | 5.37 | 6.1 |
| `aligned` | `stereo_aligned`（ResNet-34，对齐后的标签） | `prep` | 4.11 | 8.4 |
| `full` | `stereo_full`（整图训练） | `aligned` | 2.44 | 15.8 |
| `legacy` | `teacher_dino_v2`、`stereo_legacy_all`、`legacy_all_cache` | `dino` | 1.12 | 8.3 |
| `adino` | `stereo_aligned_dino`、`stereo_dino3_fine` | `aligned`、`dino` | 2.21 | 10.6 |
| `adinov2` | `stereo_aligned_dinov2`、`stereo_dino2_fine` | `aligned`、`dino` | 1.70 | 10.6 |
| `cnnall` | `stereo_cnn_all`、`cnn_all_cache` | `cnn` | 1.25 | 8.0 |
| `heads` | 第一批融合头：`aligned_base`、`refine_v1`、`refinement`、`teachers_v2`、`refinement_v2`、`dino_relative`、`distribution`、`distribution_three`、`distribution_full`、`distribution_capacity` | `cnn`、`legacy`、`aligned` | 2.86 | 10.6 |
| `finfull` | `stereo_final_full` | `full` | 1.01 | 15.1 |
| `findino2` | `stereo_final_dino2` | `adinov2` | 1.43 | 15.6 |
| `findino3` | `stereo_final_dino3` | `adino` | 1.43 | 15.6 |
| `wide` | `stereo_wide`（由 `stereo_dino3_fine` 加宽而来的 48 通道网络） | `adino` | 1.05 | 12.1 |
| `finwide` | `stereo_final_wide` | `wide` | 1.18 | 19.9 |
| `v3a` | `teachers_v3`（训练集上的预测和偏移网络） | `cnn`、`legacy`、`adino`、`adinov2`、`full` | 0.31 | 3.7 |
| `v3b` | `distribution_v3_matching`、`v3_all`、`distribution_v3_sgm`、`extra_wide`、`extra_wide_all` | `v3a`、`heads`、`cnnall`、`wide` | 1.33 | 12.1 |
| `final` | `final_teachers`（六个最终网络的预测和偏移网络）、`final_head` | `v3b`、`legacy`、`finwide`、`findino3`、`findino2`、`finfull` | 0.73 | 12.1 |
| `assemble` | 把流程拷贝到 `$OUT/main` | `final` | < 0.01 | - |

总计 35.3 GPU 小时；把各组作为并行作业运行时，最长的依赖链约 12 小时。用组装好的推理包在 415 对测试图像对上推理，单卡耗时 671 s（约 8 GB）。

融合头按一条链训练：每个头从前一个头开始（`runs.json` 中的 `resume`），增加了输入通道或宽度的头从前一个头开始、新增权重置零（`expand_refiner.py`），使它的初始输出不变。一个头读取的预测缓存，是同一代立体匹配网络在训练集上的预测，并经过各自偏移网络的校正。

## 随机种子

每次训练在权重初始化、数据采样和数据增强上都有固定的随机种子（`runs.json` 中的 `seed`）；偏移网络的随机种子取自 `train.sh` 中的命令行参数（或脚本的默认值）。`src/ddp1.py` 打开 PyTorch 的确定性算法（`DETERMINISTIC=1`，默认开启；没有确定性版本的操作只给出警告），因此结果在不同 GPU 和库版本之间仍会略有差异。

## 冒烟测试

`SMOKE_TEST=1` 在每个城市最多 10 对组成的子集上训练，每次训练跑 `SMOKE_STEPS` 步（默认 4），每个偏移网络跑 500 步，然后组装推理包；它用来检查整条流程。保留的检查点都是最后一个检查点的拷贝。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/whustereo-full) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。训练用到了 DINOv3 ViT-L/16 SAT-493M，它按 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 分发。其他预训练模型和数据集沿用各自的许可。
