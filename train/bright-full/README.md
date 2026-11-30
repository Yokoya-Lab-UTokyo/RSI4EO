[English](README.md) | [简体中文](README_zh.md)

# BRIGHT building damage (optical + SAR), full labels — training from scratch

`train.sh` trains every network of the final ensemble on **one GPU** from the 2,918 supplied
training pairs and the pretrained encoders (satellite DINOv3 ViT-L/16, DINOv2 ViT-L,
ResNet-34/50/101, Swin-T, VMamba-T), then assembles the inference pipeline in `$OUT/main/`.
`$OUT/main/run.sh INPUT_DIR OUTPUT_DIR` writes one 8-bit class mask (0 background, 1 intact,
2 damaged, 3 destroyed) per `pre/NAME.tif` + `post/NAME.tif` pair.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/bright-full/`](../../tasks/bright-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Layout

| Path | Content |
|---|---|
| `train.sh` | Entry point. Runs the stages below in order, or one group of them (see Usage); finished stages are marked in `.done/` and skipped on re-run. |
| `tools/` | Data preparation: training cache and holdout split, projected tile coordinates, event subset. |
| `stages/<stage>/` | The training code of each stage (stages use different versions of `train_net.py` / `net.py`), plus a common single-GPU change, see below. |
| `common/vrank.py` | Single-GPU execution of 4-process data-parallel training. |
| `infer/` | Inference code and ensemble configuration (`ensemble.json`), copied as is into `$OUT/main/`. |

## Stages

| Stage | Network(s) | Initialisation | Steps used (of schedule) |
|---|---|---|---|
| data | cache, metadata, geo statistics, building regions | — | — |
| base | R34 + satellite DINOv3 | pretrained encoders | 3,000 (12,000) |
| geo | + projected coordinates | base | 2,000 and 6,000 (24,000) |
| geo_all | + learned geographic prior, all pairs | geo @2k + 10k-step prior pretraining | 4,000 (8,000) |
| swin | Swin-T + DINOv3 | pretrained | 4,000 and 6,000 (16,000), weight average |
| swin_all | Swin-T, all pairs | swin average | 2,000 (5,000) |
| vmamba | VMamba-T + DINOv3 | pretrained | 8,000 (14,000) |
| dual | R34 + optical DINOv3 + SAR DINOv3, all pairs | geo @2k + pretrained SAR branch | 4,000 (8,000) |
| dino2 / r101 | DINOv2 + R50, then deepened to R101 | pretrained / R50 @4k | 4,000 (12,000) / 2,000 (4,000) |
| hybrid | Swin-T optical + VMamba-T SAR | swin_all @2k + vmamba @8k | 2,000 (4,000) |
| specialist | hybrid fine-tuned on the Mexico, Ukraine and Libya pairs | hybrid @2k | 1,500 (2,500) |
| region | paired-image region classifier | geo @2k encoders | 2,000 (8,000), then all pairs 3,000 |
| region_sar | region classifier + SAR DINOv3 | region + dual @4k | 1,500 (2,500); normalisation statistics averaged over steps 1,000/1,500 |

Learning-rate schedules always use the full planned length; training stops at the step whose
checkpoint is used. Saved weights are the exponential moving average of the parameters.

## Single-GPU execution

The schedules are defined for 4-process data-parallel training (`torchrun --nproc_per_node=4`, DistributedDataParallel).
`common/vrank.py` runs the same computation on one GPU without changing any hyper-parameter:

* each optimizer step processes the four per-process batches in turn (same samples, same order as
  `DistributedSampler(shuffle=False)`), and the gradient is their mean;
* each of the four virtual processes keeps its own batch-norm running statistics and CUDA random
  stream; the saved checkpoint uses process 0's statistics, or their mean where `--average-bn` was set;
* the Dice statistics that were summed across processes (`--global-dice`) are computed exactly with
  a first no-gradient pass that collects the per-process sums;
* the wall-clock guard (`--max-seconds`) is disabled; none of the used checkpoints was affected by it.

Seeds: each run has its own seed (`--seed`); the three initialisation scripts that create
new layers use seed 20261124. cuDNN runs in deterministic mode.

## Usage

```
OUT=/path/to/out bash train.sh                          # everything, in order
OUT=/path/to/out bash train.sh <group>                  # one group (or TRAIN_STAGE=<group>)
SMOKE_TEST=1 OUT=/path/to/out bash train.sh            # 30 steps per training: checks the chain
```

Groups run as separate single-GPU jobs sharing the two work directories; each group checks that
the groups it depends on have finished and stops with exit code 3 otherwise.

| Group | Needs | Stages |
|---|---|---|
| prep | — | data preparation |
| geo | prep | base, geo |
| swin | prep | swin, swin_all |
| vmamba | prep | vmamba |
| dino2 | prep | dino2, r101 |
| dual | geo | dual |
| side | geo | geo_all, region |
| hybrid | swin, vmamba | hybrid, specialist |
| final | dual, side, dino2, hybrid | region_sar, then assembles `$OUT/main` |

The longest chain is prep → swin → hybrid → final.

Expected inputs inside the container: `/app/data/train/{pre,post,labels}`, `/opt/checkpoints`,
`/opt/reference/ChangeMamba` (VMamba code; the selective-scan CUDA kernel must be installed).

## Time and memory (one GB200 GPU per group)

| Group | Hours |
|---|---|
| prep | 0.0 |
| geo | 3.5 |
| swin | 4.2 |
| vmamba | 3.0 |
| dino2 | 3.1 |
| dual | 1.4 |
| side | 2.1 |
| hybrid | 2.2 |
| final | 0.2 |

Total 19.9 GPU-hours; with the groups as parallel jobs the longest chain takes about 6.7 h.
Peak GPU memory of a training job: 41 GB.

The two work directories `/app/cache` (training cache, about 20 GB) and `/app/methods/main`
(metadata, weights, logs) must be writable and shared by all groups of a run. Training data:
`/app/data/train/{pre,post,labels}` (the BRIGHT training pairs); pretrained encoders and the
ChangeMamba code at the paths listed in the model card.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-full) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), following the license of the BRIGHT data. Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
