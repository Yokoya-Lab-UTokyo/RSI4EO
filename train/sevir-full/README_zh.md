[English](README.md) | [简体中文](README_zh.md)

# SEVIR VIL 临近预报：从头训练 11 个网络的集成

输入：过去 13 帧 VIL（`uint8`，384 x 384）。输出：接下来的 12 帧（提前 5 到 60 分钟）。所有网络都从随机初始化开始，只用训练事件训练（不用预训练权重，不用外部数据）。

> **运行环境**：在任务包 [`tasks/sevir-full/`](../../tasks/sevir-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

## 数据

SEVIR 数据集（Veillette et al., NeurIPS 2020；在 AWS Open Data registry 上公开）的 VIL 类型，2017 年 6 月到 2018 年 12 月的事件（11,906 个）。代码从 `/app/data/train` 读取数据（需建好该路径或符号链接）：

```
/app/data/train/events/<event>.npy   one event: 49 frames 5 minutes apart, uint8, shape (49, 384, 384)
/app/data/train/events.csv           per event, in time order: start time (UTC), storm or random, latitude, longitude
```

## 运行

```
OUT=/path/out WORK=/path/work bash train.sh        # all stages on one GPU, then builds $OUT/main
SMOKE_TEST=1 OUT=... WORK=... bash train.sh        # every stage for a few steps, to check the chain
$OUT/main/run.sh /path/to/inputs /path/to/out      # inference (absolute paths)
```

`train.sh` 中断后可以重新启动：已完成的阶段会跳过，正在进行的阶段从最后一个检查点继续（每 1000 步写一次）。`$OUT/main` 中会放入来自 `infer/` 的推理代码、`inference.json` 和 11 个权重文件。依赖：带 CUDA 的 PyTorch 2.x、NumPy、OpenCV。

## 训练内容

`configs/stages.json` 按依赖顺序列出 32 个阶段。每个阶段用固定的参数和随机种子运行 `src/train_nowcast.py`，训练到 `stop_step` 为止（余弦学习率调度按 `--steps` 设定）。传给下一阶段的是固定某一步的 EMA 权重或原始权重，或者在本地留出日上得分最好的 EMA 权重（每 2000 步和最后一步在固定留出子集的前 64 个批次上评分；标准：对每个阈值取最佳概率截断下的 CSI，再对各阈值取平均）。

* 数据文件：`src/make_split.py` 每月随机留出一个完整的日子（随机种子 1729），作为固定的本地留出集；`src/event_stats.py` 计算每个事件的超阈值频率，用于按强度加权采样。它们预期的 SHA-256 值在 `configs/data_files.json` 中。
* 网络家族（`src/nowcast.py` 和各模型文件）：带光流输入、运动对齐历史和全局注意力的残差 U-Net；带共享的运动形变解码器的平流模型；SimVP 式的时间平移器；以及对已训练的父网络做保持函数不变的通道扩展、以此初始化的加宽变体。
* 每个网络对每个预报时效预测六个 VIL 阈值（16、74、133、160、181、219）的超阈值概率，训练使用加权 BCE、Dice 类重叠项和辅助的强度/运动损失，随机 25 帧窗口，旋转/翻转/缩放增强和 EMA。
* 链（父 -> 子）：例如 `direct_c -> balanced_f -> balanced_k -> direct_x`、`motion_d -> temporal_h -> storm_r -> storm_ag`、`motion_a -> advective_i -> advective_t -> short_z`、`motion_a -> aligned_g -> attention_l -> wide_aa -> wide_ac`、`simvp_smoke -> simvp_o -> simvp_u -> heavy_ah`、`simvp_o -> wide_ab / wide_ae`。之后，最终网络中的 9 个再在包括留出日在内的全部事件上微调 20k 步（`--all-data`）。

最终集成（`infer/inference.json`）以固定的按时效/按阈值权重和线性 logit 校准组合 11 个网络，对八个翻转/旋转视图取平均，做轻度的空间平滑，再用固定的按时效截断值把概率转换为 VIL 等级。

## 并行运行各阶段

`configs/parts.json` 把各阶段分成 8 个部分。各部分作为共用 `WORK` 的独立单卡作业运行；一个部分在其 `after` 列表中的部分都完成后才开始。最后再调用一次来构建 `$OUT/main`：

```
TRAIN_STAGE=<part> OUT=... WORK=... bash train.sh      # one part
TRAIN_STAGE=assemble OUT=... WORK=... bash train.sh    # after all parts: build $OUT/main
```

| 部分 | 前置 | 阶段数 | 实测时间（单卡） | 显存峰值 |
|---|---|---|---|---|
| `direct` | | 5 | 3.5 h | 23 GB |
| `storm` | | 6 | 5.2 h | 21 GB |
| `motion` | | 1 | 0.8 h | 16 GB |
| `advective` | `motion` | 5 | 4.1 h | 24 GB |
| `wide` | `motion` | 6 | 5.1 h | 23 GB |
| `simvp` | | 2 | 2.6 h | 29 GB |
| `simvp_u` | `simvp` | 4 | 2.8 h | 32 GB |
| `simvp_w` | `simvp` | 3 | 3.6 h | 62 GB |

时间和显存均在一块 NVIDIA GB200 上测得（显存每 5 分钟采样一次）。

在一块 GPU 上依次运行，全部部分约需 27.7 GPU 小时（99,844 s）。每个部分各用一块 GPU 时，墙钟时间由最长的链（`simvp` 之后接 `simvp_w`，约 6.2 h）决定。

## 确定性

每个阶段都为 Python、NumPy、PyTorch（CPU 和 CUDA）以及数据加载器设置随机种子；训练窗口由以（随机种子，样本索引）为键的 NumPy 生成器抽取。cuDNN 以确定性模式运行（`TRAIN_DETERMINISTIC=0` 恢复自动调优）。部分 CUDA kernel（例如 `grid_sample` 的反向传播）仍不是确定性的，所以多次训练的结果非常接近，但不逐位相同。

## 结果

| | CSI-M（测试集：2019 年 6 月到 11 月 4,053 个事件中的 12,159 个样本） |
|---|---|
| 用本代码训练的集成 | 0.4760 |
| 论文报告值 | 0.4761 |

测试集上的单卡推理：约 46 min（2,778 s），显存峰值约 15 GB（一块 NVIDIA GB200）。

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。训练得到的权重在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/sevir-full) 上，以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。其他预训练模型和数据集沿用各自的许可。
