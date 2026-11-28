[English](README.md) | [简体中文](README_zh.md)

# HRSID ship instance segmentation: training on one GPU

Trains the HRSID ship instance-segmentation pipeline (seven Cascade Mask R-CNN detectors,
three prompted U-Net mask refiners and a pixel corrector) from the HRSID training
annotations and public pretrained encoders, on a single GPU with fixed seeds. The trained
weights and the inference code are published separately (Hugging Face, `hrsid-full/`).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/hrsid-full/`](../../tasks/hrsid-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Data and base models

* HRSID training split: 3,090 images (9,135 ships) in COCO format, expected at
  `/app/data/train/annotations.json` and `/app/data/train/images/`.
* Pretrained encoders, expected under `/opt/checkpoints`:
  * `hf/dinov3-vitl16-pretrain-sat493m/` (Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m`),
  * `hf/dinov2-large/` (Hugging Face `facebook/dinov2-large`),
  * `torch/hub/checkpoints/resnet34-b627a593.pth`, `resnet50-11ad3fa6.pth`,
    `resnet101-cd907fc2.pth` (torchvision ImageNet weights).
* detectron2 source tree at `/opt/reference/detectron2` (its `configs/Base-RCNN-FPN.yaml`
  and `tools/convert-torchvision-to-d2.py` are used).

Software used: Python 3.12.3, PyTorch 2.14.1 (CUDA 13.0), torchvision 0.29.1, detectron2 0.6, transformers 5.19.0, segmentation-models-pytorch 0.5.0, pycocotools, OpenCV, NumPy.

## Running

```
OUT=/path/to/out WORK=/path/to/work bash train.sh               # all stages in order
SMOKE_TEST=1 OUT=smoke-out WORK=smoke-work bash train.sh        # a few steps per stage, to test the chain
DRY_RUN=1 OUT=dry-out WORK=dry-work bash train.sh               # print the commands only
```

The trained pipeline (inference code from `infer/` plus the files in
`configs/final_weights.txt`) is written to `$OUT/main/`; `bash $OUT/main/run.sh <images> <predictions>`
runs it. `$WORK` keeps every stage's weights and logs, and a marker per finished stage
in `$WORK/done/`, so an interrupted run continues with the next stage.

## Stages

Each stage runs one training script with the arguments written in `train.sh`.
`configs/stage_code.tsv` names the version of the training code each stage uses
(files under `code_versions/<module>/<version>.py`, checksums in `code_versions/SHA256.tsv`);
`configs/stage_deps.tsv` lists which stages each stage reads from.

1. `prep`: convert the ResNet-50 weights to detectron2 format; split the training images by
   scene into `splits/train.json` (106 scenes), `splits/val.json` (11 scenes, used for
   checkpoint tracking inside the refiner scripts) and `splits/full.json` (all images).
2. `r101_base`: write `configs/r101_strong.yaml`; convert the ResNet-101 weights.
3. `r50_split`: ResNet-50 Cascade Mask R-CNN on the train scenes, batch 32, cosine schedule
   over 10,000 steps; the step-2,000 weights and the step-3,000 EMA are kept and training
   stops after step 3,000.
4. `hard_train_raw`: raw detections of the step-2,000 detector on the train scenes, used as
   hard examples for the first ResNet-50 refiner.
5. `r50_full`: ResNet-50 detector on all images from the step-3,000 EMA (batch 24, 6,000 steps).
6. Mask refiners (U-Nets prompted with a box, trained on crops around each ship):
   `refiner_split` → `refiner_aligned` → `refiner_native_split` → `refiner_native_context`
   → `refiner_dinov2_context` → `refiner_dinov2_context_full`;
   `refiner_r50_detail` (cosine schedule over 8,000 steps, stopped at step 4,900) →
   `refiner_r50_clean` → `refiner_r50_context` → `refiner_r50_context_full`;
   `refiner_r50_context` → `refiner_r101_context_split` → `refiner_r101_context_full`.
   A stage that continues from another one starts from its `best.pth`, the EMA with the
   best mask IoU on the 11 tracking scenes.
7. Pixel corrector: `pixel_raw_context_split` → `pixel_raw_context_full`.
8. Detectors on all images, each starting from `r50_full` or from ImageNet weights:
   `sat_detector_fixed` (+ DINOv3-SAT) → `sat_micro_full` (384 px crops; cosine schedule
   over 8,000 steps, the step-4,000 EMA is kept and training stops there);
   `dinov2_detector_full` (+ DINOv2) → `dinov2_tiled_full` (512 px crops);
   `r50_tiled_full` (512 px crops) → `r50_micro_full` (384 px crops);
   `grown_r101_full` (ResNet-50 detector grown to ResNet-101); `r101_full` (ResNet-101).
9. `assemble`: copy the inference code and the final weights into `$OUT/main/`.

## Parallel jobs and measured time

`train.sh` takes an optional group name, so independent parts can run as separate
single-GPU jobs that share one `WORK` (the result is the same as a serial run). Times
below are measured on one NVIDIA GB200 GPU per group.

| Group | Stages | Runs after | Time | Peak GPU memory (nvidia-smi) |
|---|---|---|---|---|
| `base` | prep, r101_base, r50_split, hard_train_raw, r50_full | - | 6,136 s (1.7 h) | 43 GiB |
| `refine` | mask refiners, pixel corrector | base | 12,185 s (3.4 h) | 23 GiB |
| `sat` | sat_detector_fixed, sat_micro_full | base | 9,992 s (2.8 h) | 64 GiB |
| `dinov2` | dinov2_detector_full, dinov2_tiled_full | base | 11,874 s (3.3 h) | 67 GiB |
| `r50` | r50_tiled_full, r50_micro_full, grown_r101_full, r101_full | base | 13,426 s (3.7 h) | 34 GiB |
| `assemble` | build `$OUT/main` | refine, sat, dinov2, r50 | 10 s | - |

All groups together: 53,623 GPU-seconds (14.9 GPU-hours). Run as six jobs, the longest
chain is `base` → `r50` → `assemble`, 19,572 s (5.4 h). With a batch scheduler, chain the
jobs by dependencies, e.g. on PBS `qsub -W depend=afterok:<base job id> ...` for the four
middle groups and `afterok:<id>:<id>:<id>:<id>` for `assemble`.

## Random seeds

Each training script takes a random seed for weight initialisation and data sampling (the
`--seed` argument, or the script default: 42 for detectors, 123 for refiners, 1731 for the
pixel corrector). `tools/run_seeded.py` starts every script with fixed seeds for Python,
NumPy and PyTorch (`TRAIN_SEED`, default 20261124), including the per-sample random
generators of the data loaders, and sets `cudnn.deterministic=True`,
`cudnn.benchmark=False` (`CUDNN_DETERMINISTIC=0` turns the cuDNN part off). Some CUDA
kernels (e.g. ROIAlign backward) are not bitwise deterministic, so repeated runs agree
closely but not bit for bit.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
