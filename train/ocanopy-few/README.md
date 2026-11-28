[English](README.md) | [简体中文](README_zh.md)

# Open-Canopy canopy height (1,000 labelled tiles): training

`train.sh` trains, on **one GPU**, every network that the final six-network height-regression
ensemble depends on, generates the two pseudo-label sets used for semi-supervised training, and
assembles the inference package in `$OUT/main` (`run.sh`, inference code, `inference.json`, the
six weight files). Inputs are SPOT 6-7 four-band tiles (red, green, blue, near infrared, 1.5 m);
outputs are uint16 height maps in decimetres.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/ocanopy-few/`](../../tasks/ocanopy-few), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh      # all stages, in order
# -> $OUT/main/run.sh <input_dir> <output_dir>
```

## Inputs

The paths are fixed in the code:

| Path | Content | Source |
|---|---|---|
| `/app/data/train/images/<id>.tif` | 66,339 training tiles, 667 x 667 pixels (1 km x 1 km), 4 bands `uint8` | Open-Canopy training split |
| `/app/data/train/heights/<id>.png` | height maps of 1,000 of these tiles, 16-bit, decimetres | Open-Canopy (LiDAR HD) |
| `/app/data/train/masks/<id>.png` | scored pixels of each height map (8-bit, 1 = scored) | Open-Canopy |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/` | DINOv3 ViT-L/16, SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth` | ResNet-34, ImageNet | torchvision |

Tiles without a height map are used only for pseudo-labels. Open-Canopy:
<https://huggingface.co/datasets/AI4Forest/Open-Canopy> (<https://arxiv.org/abs/2407.09392>).

Software: Python 3, PyTorch with CUDA, torchvision, `transformers` with DINOv3 support, rasterio,
OpenCV, NumPy.

## Model

`CanopyDINO` (`src/canopy_model.py`): DINOv3 ViT-L/16 (last 12 blocks trained; optional NIR
patch embedding, optional CLS-token context modulation, optional 2-4x input upsampling) with a
ResNet-34 detail branch on all four bands and a full-resolution regression head. Training
(`src/train_canopy.py`): masked L1 in metres, AdamW (weight decay 0.02), warm-up then cosine
decay to 10 %, bf16 autocast, EMA 0.995 (the EMA weights are evaluated and saved), random crops
with D4 or no geometric augmentation. Semi-supervised runs add pseudo-labelled crops weighted by
teacher disagreement (`src/canopy_pseudo_data.py`).

A height-stratified 100-tile holdout is drawn from the labelled tiles (`tile_stats.py`, then
`prepare_data.py`, seed 2026: 10 tiles from each decile of mean height); the other 900 tiles
train the first-round networks, and all 1,000 tiles train the final networks. The holdout only
produces log lines; checkpoints are taken at fixed steps.

The final pipeline averages F2-F7 with fixed weights, two networks at two window sizes
(`infer/inference.json`); `infer/run.sh` splits the test tiles over the visible GPUs.

## Stages

`init` is the checkpoint a run starts from; `kept` are the checkpoint steps written as
`weights/<run>_s<step>.pt`; a run stops after its last kept step, while its learning-rate
schedule spans the full iteration count.

| # | Run | Tiles | Init | Iters | Kept | Seed |
|---|---|---|---|---|---|---|
| 1 | `dino12` | 900 | pretrained | 6,000 | 5,500 | 42 |
| 2 | `dino12hybrid` | 900 | pretrained | 8,000 | 6,500 | 44 |
| 3 | `dino12_fullres` | 900 | 1 @5,500 | 12,000 | 6,000 | 142 |
| 4 | `dino_nir` | 900 | 3 @6,000 | 8,000 | 5,000 | 144 |
| 5 | `dino_wide` | 900 | pretrained | 10,000 | 8,000 | 304 |
| 6 | `dino_context` | 900 | 5 @8,000 | 6,000 | 2,000 | 405 |
| 7 | `dino_up2` | 900 | 2 @6,500 | 10,000 | 7,000, 9,000 | 401 |
| 8 | `dino_up3` | 900 | 7 @7,000 | 12,000 | 5,000 | 406 |
| 9 | `up2_orientation` | 900 | 7 @9,000 | 6,000 | 3,000 | 411 |
| 10 | `up2_context` | 900 | 6 @2,000 | 10,000 | 7,000 | 413 |
| 11 | `up3_orientation` | 900 | 8 @5,000 | 5,000 | 1,000, 4,000 | 419 |
| 12 | `up2_nir` | 900 | 9 @3,000 | 7,000 | 3,000 | 421 |
| 13 | `up4_orientation` | 900 | 11 @4,000 | 6,000 | 6,000 | 425 |
| P3 | `pseudo_v3` | all unlabelled | teacher: 9, 10, 6, 4 (`configs/teacher_v3.json`) | - | - | - |
| 14 | `semi_v3wide` | 900 + P3 | 10 @7,000 | 10,000 | 7,000 | 424 |
| 15 | `semi_v3nir` | 900 + P3 | 12 @3,000 | 12,000 | 11,000, 12,000 | 427 |
| P4 | `pseudo_v4_16k` | 16,384 unlabelled (seed 2027) | teacher: 14, 15 @11,000, 11 @4,000, 6 (`configs/teacher_v4_compact.json`) | - | - | - |
| 16 | `semi_v4` | 900 + P4 | 14 @7,000 | 8,000 | 2,000 | 439 |
| F1 | `final_up2` | 1,000 | 7 @9,000 | 6,000 | last | 408 |
| F2 | `final_orientation` | 1,000 | F1 | 3,000 | last | 417 |
| F3 | `final_context` | 1,000 | 6 @2,000 | 6,000 | last | 409 |
| F4 | `final_up3` | 1,000 | 11 @1,000 | 4,000 | last | 422 |
| F5 | `final_up4` | 1,000 | 13 @6,000 | 4,000 | last | 433 |
| F6 | `final_semi_v3nir` | 1,000 + P3 | 15 @12,000 | 4,000 | last | 434 |
| F7 | `final_semi_v4` | 1,000 + P4 | 16 @2,000 | 4,000 | last | 444 |

All other hyper-parameters (batch, crop, width, learning rates, input scale, evaluation window,
pseudo-label weighting) are written out per run in `train.sh`. P3 is produced by
`src/generate_pseudo_v3teacher.py` (unweighted teacher spread as uncertainty), P4 by
`src/generate_pseudo.py` (weighted spread). Each tile's pseudo-label depends only on that tile.

## Seeds and determinism

Each run seeds Python, NumPy and PyTorch (CPU and CUDA) with its seed above and draws every
training crop from a generator seeded by (seed, sample index); the data loaders use seeded
generators. `TRAIN_SEED` (default 20261124) is the random seed of the pseudo-label generators.
`PYTHONHASHSEED=0`. cuDNN runs in deterministic mode (`CANOPY_CUDNN_DETERMINISTIC=0` restores
the autotuned kernels). Some GPU kernels are not deterministic, so repeated runs give close but
not bit-identical weights.

## Usage

```
OUT=/path/to/out WORK=/path/to/scratch bash train.sh                 # everything, one job
SMOKE_TEST=1 OUT=... WORK=... bash train.sh                           # short end-to-end test
TRAIN_STAGES="dino12 dino12_fullres" OUT=... WORK=... bash train.sh   # only these stages
bash $OUT/main/run.sh <input_dir_with_tifs> <output_dir>               # inference
```

`SMOKE_TEST=1` trains every run for `SMOKE_STEPS` updates (default 20), labels
`SMOKE_PSEUDO_TILES` tiles per pseudo-label set (default 16) and evaluates on 8 holdout tiles.

`train.sh` skips stages whose marker (`weights/<run>.done`, `<pseudo set>.done`, `data.done`)
exists in `$WORK`, so an interrupted run resumes by calling it again with the same `WORK`; an
interrupted pseudo-label stage continues with the tiles not yet written. Before a pseudo-label
set is marked finished, `train.sh` checks that every selected unlabelled tile has a height and
an uncertainty map.

## Parallel jobs

The stage graph has independent branches, so the same result can be produced by several
single-GPU jobs that share one `$WORK` (and `$OUT`): `train.sh SEGMENT` (or
`TRAIN_STAGE=SEGMENT`) runs one segment of the table below. Start each segment as one job with
one GPU once the segments in "After" have finished (for example with job dependencies in your
scheduler); every network is still trained on one GPU with the same seed, so the result is the
same as one sequential job. Pseudo-label sets are split into shards (`p3_*`, `p4_*`); the
following whole-set stage (`p3_all`; `pseudo_v4_16k` at the start of `semi_v4`) fills in any
missing tile and marks the set finished. Segments that run at the same time never write the same
file (the training code is copied once, by `data`), and only `assemble` writes `$OUT/main`; it
comes last.

Times are measured on one NVIDIA GB200 per job with deterministic cuDNN; memory is the peak GPU
memory of the segment (sampled every 5 minutes).

| Segment | Stages | After | Time | Peak GPU memory |
|---|---|---|---|---|
| `data` | data | - | < 1 min | - |
| `nir` | dino12, dino12_fullres, dino_nir | data | 25 min | 21 GB |
| `context` | dino_wide, dino_context, up2_context | data | 51 min | 35 GB |
| `up2` | dino12hybrid, dino_up2, up2_orientation | data | 50 min | 44 GB |
| `up2nir` | up2_nir | up2 | 10 min | 38 GB |
| `up3` | dino_up3, up3_orientation | up2 | 39 min | 44 GB |
| `final_a` | final_up2, final_orientation, final_context | context, up2 | 58 min | 44 GB |
| `final_b` | up4_orientation, final_up3, final_up4 | up3 | 62 min | 44 GB |
| `p3_0` ... `p3_3` | pseudo_v3, shard 0-3 of 4 | nir, context, up2 | 29 min each | 15 GB |
| `p3_all` | pseudo_v3 (complete the set) | p3_0-3 | 1 min | - |
| `semi_nir` | semi_v3nir | p3_all, up2nir | 59 min | 54 GB |
| `semi_wide` | semi_v3wide | p3_all | 43 min | 65 GB |
| `final_c` | final_semi_v3nir | semi_nir | 20 min | 54 GB |
| `p4_0` ... `p4_2` | pseudo_v4_16k, shard 0-2 of 3 | up3, semi_nir, semi_wide | 21 min each | 10 GB |
| `semi_v4` | pseudo_v4_16k (complete), semi_v4, final_semi_v4 | p4_0-2 | 30 min | 50 GB |
| `assemble` | builds `$OUT/main` | final_a, final_b, final_c, semi_v4 | < 1 min | - |

## Resources

- Training: about 10.4 GPU-hours in total on GB200 (37,560 s); run as one sequential job, about
  10.5 h. With the segments above as parallel single-GPU jobs, the inference package is ready
  after about 3.6 h.
- Peak GPU memory: up to about 65 GB (`semi_v3wide`); most runs need 20-55 GB.
- Disk for `$WORK`: about 68 GB (label cache, about 25 kept checkpoints of about 1.3 GB, and the
  pseudo-label sets).
- Inference on the 13,675 test tiles: about 2.1 h on one GPU, peak GPU memory about 23 GB.
- Test score of the resulting model: 0.6597 (`1 - MAE / 8`; MAE 2.722 m).

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-few) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
