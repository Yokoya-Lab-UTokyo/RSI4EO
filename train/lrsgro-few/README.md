[English](README.md) | [简体中文](README_zh.md)

# LRS-GRO (few-label setting)

This setting trains nothing: the pipeline uses the frozen `Qwen3-VL-8B-Instruct` model
(<https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct>) and reads the 114 labelled LRS-GRO training questions,
their answers and the training images at run time as prompt examples. The method is described in the model folder
`lrsgro-few/` (same inference files as `infer/` here).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/lrsgro-few/`](../../tasks/lrsgro-few), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

`train.sh` only assembles the pipeline:

```
OUT=/path/to/out ./train.sh
```

checks that the base model is at `/opt/checkpoints/hf/Qwen3-VL-8B-Instruct` and the training
images, questions and answers are at `/app/data/train/`, then copies `infer/` into `$OUT/main`.
`$OUT/main/run.sh <input_dir> <output_dir>` answers the questions.

| | |
|---|---|
| Training | none |
| Single-GPU wall time on the test split (9,734 questions on 908 images) | about 6.3 h (22,600 s) |
| Peak GPU memory | about 45 GB (measured on 240 training questions) |

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The model has no trained weights; its inference package is on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lrsgro-few). Other pretrained models and the datasets keep their own licenses.
