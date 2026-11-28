[English](README.md) | [简体中文](README_zh.md)

# OpenEarthMap land cover, six labelled tiles — training from scratch

This recipe trains the final three-model segmentation ensemble for OpenEarthMap (8 land-cover
classes) from six labelled 1024x1024 tiles, 4,194 unlabelled tiles and public pretrained
backbones, on one GPU, and assembles the inference package `$OUT/main/` (entry point
`run.sh <input_dir> <output_dir>`, one class-index PNG per GeoTIFF).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/oem-few/`](../../tasks/oem-few), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Inputs

| What | Where |
|---|---|
| Six labelled tiles (one per continent; all eight classes together) | `/app/data/train/{images,labels}` |
| 4,194 unlabelled tiles | `/app/data/unlabeled/images` |
| DINOv2 ViT-L, DINOv3 ViT-L/16 SAT-493M | `/opt/checkpoints/hf/` |
| ImageNet ResNet-34 and ResNet-101 | `/opt/checkpoints/torch/hub/checkpoints/` |

## Run

```bash
RECIPE=$PWD WORK=/path/to/scratch OUT=/path/to/output CUDA_VISIBLE_DEVICES=0 bash train.sh
# quick end-to-end check of the chain (two steps per training run, eight tiles per labelling pass):
SMOKE_TEST=1 RECIPE=$PWD WORK=... OUT=... bash train.sh
```

Each training run has its own fixed seed (`--seed` in `train.sh`); cuDNN runs deterministically.
A finished step is skipped when `train.sh` is started again with the same `WORK`.

## Method

Eight rounds of self-training. In each round a fixed teacher ensemble labels the unlabelled pool
(sliding windows at several sizes and scales, flips/rotations, optional whole-image view and
class-wise weights; `configs/teacher_round*.json`); pixels below a confidence threshold are
ignored. From round 6 on the teacher probabilities are also stored and the students add a
distillation loss on them. Students mix labelled crops (class-balanced) and pseudo-labelled
crops, keep an exponential moving average of their weights, and in some runs refine the
pseudo-labels online with their own average model.

| Code | What |
|---|---|
| `code/train_dino.py` | one training run (backbones: DINOv2, DINOv3, DINOv2 + DINOv3, ResNet-101, DINOv2 with whole-image context; decoders: dense, pixel) |
| `code/infer.py` | sliding-window ensemble prediction; also writes the pseudo-labels |
| `code/index_pseudo.py` | per-tile class counts of a pseudo-label set (class-balanced sampling) |
| `code/merge_lora.py` | folds low-rank adapters into the encoder before full fine-tuning |
| `tools/color_stats.py` | colour statistics of the unlabelled tiles (style augmentation) |
| `tools/combine_encoders.py`, `tools/scene_init.py` | initialisations built from trained models |

Chains of the three final models (snapshot step in parentheses):

- `model_r7_fast_soft` (2000): d2_frozen → d2_st_lora → merged → d2_r2_full → d2_r3_full →
  d2_r3_online (5000) → d2_r4_full → d2_r5_rate → d2_r6_distill → model_r7_fast_soft
- `model_r8_1` (1500, pixel decoder, frozen encoder): … d2_r5_rate → d2_r5_pixel →
  pixel_r6_distill → model_r7_2 (250) → model_r8_1
- `model_r8_2` (1000, whole-image context): … d2_r4_full → d2_r4_scene → d2_r5_scene →
  d2_r5_scene_native → scene_r6_static (+ encoder of d2_r5_rate) → scene_r6_joint → model_r7_4 →
  model_r8_2

The DINOv3, ResNet-101 and dual-backbone runs do not enter the final ensemble but act as teachers
(rounds 3, 4 and 6) and as an initialisation, so they are trained as well.

Each run stops after the last snapshot that a later step reads; the learning-rate schedule
depends only on `--iters`, so the snapshots are the same as with all iterations. Snapshots that
no later step reads are deleted.

## Inference package

`infer/`: `run.sh`, `infer.py`, `oem_model.py`, `oem_data.py`, `refine.py`, `inference.json`
(three models x five views: 504- and 756-pixel windows, 1.5x and 2x upscaling, whole image), plus
`weights/model_r8_2_s1000.pt`, `weights/model_r8_1_s1500.pt`, `weights/model_r7_fast_soft_s2000.pt`.

## Time and memory (one GB200 GPU)

| Round | Labelling pass (min) | Training runs (min) |
|---|---|---|
| 0 (colour statistics, first two students) | – | 2 |
| 1 | 7 | 9 |
| 2 | 30 | 31 |
| 3 | 56 | 57 |
| 4 | 32 | 46 |
| 5 | 32 | 26 |
| 6 | 161 | 14 |
| 7 | 122 | 17 |
| 8 | 62 | 9 |

Total 11.9 GPU-hours (labelling 8.4 h, training 3.5 h). Peak GPU memory 68 GB in training and
78 GB in the labelling passes. The labelling passes split the unlabelled tiles into shards
(`--shard k --shards n` of `code/infer.py`), so they can run on several GPUs at once.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-few) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), following the license of the OpenEarthMap data. Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
