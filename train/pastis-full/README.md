[English](README.md) | [简体中文](README_zh.md)

# PASTIS crop-type segmentation: training

Trains, on one GPU per process, the 25 networks of a 19-class crop-type segmentation ensemble for
Sentinel-2 time series ([PASTIS](https://github.com/VSainteuf/pastis-benchmark), 128 × 128 patches,
ten bands, true acquisition dates) and assembles the inference directory (`main/`) that is
published with the weights.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/pastis-full/`](../../tasks/pastis-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Data and pretrained weights

* Labelled training series in `PASTIS_TRAIN` (default `/app/data/train`): 1,455 patches,
  `inputs/S2_<id>.npy` (int16, `T × 10 × 128 × 128`), `inputs/metadata.json`
  (`{"<id>": {"dates": [YYYYMMDD, ...], "tile": ...}}`) and `labels/<id>.png` (class IDs 0–18, 19 = void).
* ImageNet ResNet weights from torchvision, in `/opt/checkpoints/torch/hub/checkpoints/`:
  [`resnet18-f37072fd.pth`](https://download.pytorch.org/models/resnet18-f37072fd.pth),
  [`resnet34-b627a593.pth`](https://download.pytorch.org/models/resnet34-b627a593.pth),
  [`resnet50-11ad3fa6.pth`](https://download.pytorch.org/models/resnet50-11ad3fa6.pth).
* Frozen encoders: [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
  in `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m` and
  [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) in `/opt/checkpoints/hf/dinov2-large`.
* Python 3 with PyTorch 2.14.1 (CUDA 13.0), torchvision, transformers 5.19, NumPy, SciPy,
  scikit-image, OpenCV, Pillow.

## Run on one GPU

```sh
OUT=/path/to/output WORK=/path/to/work ./train.sh          # everything, in order
OUT=/path/to/output PASTIS_SMOKE=1 ./train.sh                # quick pipeline test (32 patches, 20 steps per network)
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `OUT` | (required) | output root; the inference directory is written to `$OUT/main` |
| `WORK` | `$OUT/work` | code copies, checkpoints, logs and stage markers (`$WORK/run`) |
| `PASTIS_TRAIN` | `/app/data/train` | labelled training series |
| `PASTIS_CACHE` | `$WORK/cache` | cached seasonal composites and frozen-encoder features, about 190 GB |
| `PASTIS_CUDNN_DETERMINISTIC` | `1` | deterministic cuDNN kernels (`0` allows autotuning) |
| `PASTIS_SMOKE`, `PASTIS_SMOKE_PER_TILE` | `0`, `8` | pipeline test on a few patches per Sentinel-2 tile |

Run the inference directory with `$OUT/main/run.sh <input_dir> <output_dir>`.

## Stages

1. Per-patch class pixel counts of the training labels (`make_label_counts.py`).
2. Caches: 18-bin and 32-bin cloud-weighted seasonal composites; DINOv3 last-layer features
   (eight flips/rotations) and DINOv3 / DINOv2 multi-layer features of six seasonal RGB composites.
3. Eighteen networks trained on all labelled patches (`configs/members.tsv` lists every argument
   and seed): UTAE, pixel-temporal U-Nets with joint spectral/date layers, seasonal-composite
   U-Nets, a temporal-convolution network, a compact UTAE, a DINOv3 seasonal U-Net, and temporal
   U-Nets with ImageNet ResNet-18/34/50 encoders. AdamW, warm-up and cosine learning rate, EMA of
   the weights, class-weighted cross-entropy plus Dice (and Lovász for some), rotation/flip,
   acquisition-subset, mosaic and copy-paste augmentation; bf16 autocast.
4. Seven networks initialised from stage-3 networks: Lovász-loss fine-tunes of the four
   pixel-temporal networks with joint layers, and DINOv3 / DINOv2 fusion heads trained on top of
   frozen pixel-temporal networks.
5. Batch-normalisation statistics of the four ResNet-encoder networks recomputed on all labelled patches.
6. Weight averages of three late checkpoints for two UTAE networks.
7. Assembly of `$OUT/main`: inference code (`infer/`), `configs/ensemble.json` and the 25 networks.

`configs/ensemble.json` holds fixed inference hyperparameters: per-class weights of each network
family, the inference views (all acquisitions and, for some networks, 32 or 40 evenly spaced
acquisitions; four rotations), spectral bilateral smoothing of the class probabilities and
per-class probability scales.

## Parallel jobs

`train.sh [group]` runs one group; all groups share `WORK`, and each network is trained exactly
as in the serial run (same arguments and seed).

| Group | Networks (in order) | Needs | Wall clock |
|---|---|---|---|
| `cache` | label statistics and feature caches | – | 28 min |
| `g1` | pixel_joint_full0 → joint_lovasz_full0 → jointdino2_full0 | `cache` | 31 min |
| `g2` | pixel_joint_full1 → joint_lovasz_full1; dino_full0 | `cache` | 36 min |
| `g3` | preutae34_full0 (+ BN); utae_full1 (+ average); utae_full2 (+ average); smallseason_full0 | `cache` | 67 min |
| `g4` | preutae_full0 (+ BN); compact_full0 | `cache` | 33 min |
| `g5` | pixel_full1; pixel_full0 → pixelmultidino_full0; tcn_full0 | `cache` | 56 min |
| `g6` | pixel_joint_full3 → joint_lovasz_full3 → jointdino2_full1; pixel_joint_full2 → joint_lovasz_full2; pixel_joint_all_full0 | `cache` | 73 min |
| `g7` | preutae50_full0 (+ BN); preutae50_full1 (+ BN); utae_full3 | `cache` | 48 min |
| `assemble` | builds `$OUT/main` | `g1` … `g7` | < 1 min |

Finished stages leave a marker in `$WORK/run/done/` and are skipped when a group is started again.

## Determinism

Seeds are fixed per network (`--seed` in `configs/members.tsv`); data-loader generators use the
same seed and batch-normalisation recalibration uses seed 4919. cuDNN runs in deterministic mode;
atomic additions and `torch.compile` kernels are still not bitwise deterministic, so repeated runs
give slightly different weights.

## Time and memory (NVIDIA GB200, one GPU per job)

| | Wall clock | Peak GPU memory |
|---|---|---|
| Serial (`all`) | 6.2 h (caches 28 min, networks 5.7 h) | 41.7 GiB allocated / 50.2 GiB reserved by PyTorch for the largest network (about 51 GiB on the device) |
| Parallel (9 jobs, longest chain) | 1.7 h on the longest chain (cache 28 min + group g6 73 min) | |
| GPU hours in total | 6.2 | |

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-full) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
