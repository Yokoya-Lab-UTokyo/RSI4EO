[English](README.md) | [简体中文](README_zh.md)

# LRS-GRO（完整训练集）

这个设置不训练任何东西：流程使用冻结的 `Qwen3-VL-8B-Instruct` 模型（<https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct>），在运行时读取 LRS-GRO 的训练问题和答案，作为提示中的示例。方法说明见模型文件夹 `lrsgro-full/`（推理文件与这里的 `infer/` 相同）。

> **运行环境**：在任务包 [`tasks/lrsgro-full/`](../../tasks/lrsgro-full) 的智能体镜像里运行，下文的路径（`/app/data`、`/opt/checkpoints`）就是镜像里的路径；命令见主 README 的[快速上手](../../README_zh.md#2-从零训练模型)。

`train.sh` 只负责组装流程：

```
OUT=/path/to/out ./train.sh
```

它检查基础模型位于 `/opt/checkpoints/hf/Qwen3-VL-8B-Instruct`、训练问题和答案位于 `/app/data/train/`，然后把 `infer/` 拷贝到 `$OUT/main`。`$OUT/main/run.sh <input_dir> <output_dir>` 用来回答问题。

| | |
|---|---|
| 训练 | 无 |
| 测试集上的单卡墙钟时间（908 张影像上的 9,734 个问题） | 约 5.9 h（21,201 s） |
| 显存峰值 | 约 36 GB（在 240 个训练问题上测得） |

## 许可

本文件夹中的代码以 MIT 许可发布（[LICENSE](../../LICENSE)）。这个模型没有训练得到的权重，推理包在 [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-full) 上。其他预训练模型和数据集沿用各自的许可。
