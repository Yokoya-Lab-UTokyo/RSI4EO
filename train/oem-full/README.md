[English](README.md) | [简体中文](README_zh.md)

# OpenEarthMap land cover, full labels: training

`train.sh` trains the six segmentation networks of the OpenEarthMap 8-class land-cover
model from 2,700 labelled training tiles and pretrained encoders, on **one GPU**, and
assembles the inference package (`run.sh`, inference code, `inference.json`, weights).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/oem-full/`](../../tasks/oem-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh            # all stages, in order
# -> $OUT/main/run.sh <input_dir> <output_dir>
```

## Inputs

The paths are fixed in the code:

| Path | Content | Source |
|---|---|---|
| `/app/data/train/images/<city>_<id>.tif` | 2,700 RGB tiles (8-bit GeoTIFF) | OpenEarthMap |
| `/app/data/train/labels/<city>_<id>.png` | labels, values 1–8 (0 = no data) | OpenEarthMap |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/` | DINOv3 ViT-L/16, SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/hf/dinov2-large/` | DINOv2 ViT-L/14 | Hugging Face `facebook/dinov2-large` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth` | ResNet-34, ImageNet | torchvision |

File names have the form `<city>_<id>.tif`; the prefix before the last underscore is the
city name.

Software: Python 3, PyTorch with CUDA, torchvision, `transformers` with DINOv3 support,
NumPy, Pillow, OpenCV.

## Model

A geometric-mean ensemble of six networks (ViT encoder, DPT or UPerNet decoder, ResNet-34
detail path), each applied with overlapping windows, flips and rotations and, for three of
them, three image scales. `configs/inference.json` lists the networks, window sizes, views
and ensemble weights (fixed hyper-parameters).

| Network (`main/weights/`) | Encoder / decoder | Stages |
|---|---|---|
| `sat_context_all_2000.pt` | DINOv3-SAT / DPT | 6 → 7 |
| `v2_all_last.pt` | DINOv2 / DPT | 1 → 2 |
| `v2_fresh_average.pt` | DINOv2 / DPT | 4 (mean of updates 10k, 12k, 14k) |
| `v2_strong_8000.pt` | DINOv2 / DPT, 256 channels | 5 |
| `v2_large_1000.pt` | DINOv2 / DPT | 1 → 3 |
| `v2_uper_late_all_2000.pt` | DINOv2 / UPerNet, 256 channels | 8 → 9 |

## Stages

Each stage is one call of `src/<code>/train_dino.py` with the arguments in `train.sh`.
Each stage uses its own snapshot of the training, model and data code
(`src/rev_a` … `src/rev_g`); later snapshots add the options used by later stages.
All networks keep EMA weights (decay 0.999; 0.9997 in stage 5) and use AdamW with
layer-wise learning-rate decay, warm-up and a cosine schedule, cross-entropy + 0.5 Dice +
0.3 auxiliary loss, and bf16 autocast. The weights taken from a stage are the EMA weights
at the given update.

"2,530 tiles" is the training set without a fixed group of 170 tiles
(`dino_data.get_split`, seed 493), which every stage also uses for training-time
diagnostics; "all" is all 2,700 tiles.

| Stage | Code | Run | Data | Updates used (schedule length) | Batch × streams | Crop | Seed | Starts from |
|---|---|---|---|---|---|---|---|---|
| 1 | rev_a | dino_v2 | 2,530 | 10,000 (14,000) | 12 × 2 | 512 | 902 | encoders |
| 2 | rev_b | v2_all | all | 5,000 (5,000) | 12 × 2 | 512 | 9301 | stage 1 |
| 3 | rev_e | v2_large | 2,530 | 1,000 (8,000) | 8 × 2 | 768 | 8076 | stage 1 |
| 4 | rev_d | v2_full_scratch | all | 14,000 (14,000) | 12 × 2 | 512 | 902 | encoders |
| 5 | rev_c | v2_strong | 2,530 | 8,000 (30,000) | 12 × 2 | 640 | 8117 | encoders |
| 6 | rev_e | sat_full_scratch | all | 8,000 (12,000) | 8 × 2 | 768 | 2067 | encoders |
| 7 | rev_g | sat_context_all | all | 2,000 (6,000) | 4 × 2 | 1024 | 8261 | stage 6 |
| 8 | rev_f | v2_uper | 2,530 | 12,000 (18,000) | 8 × 2 | 640 | 5549 | encoders |
| 9 | rev_g | v2_uper_late_all | all | 2,000 (4,000) | 6 × 2 | 768 | 8569 | stage 8 |

## One GPU

Each update averages the gradients of two data streams, as two data-parallel processes
would (`src/common/rank_emulation.py`):

* `--grad-accum 2`: the two micro-batches of an update are computed one after the other
  and their gradients averaged, so the effective batch, learning rate and number of
  updates are those of the table. Each stream keeps its own data order (dataset seed +
  10000 × stream), its own Python/NumPy/CPU/CUDA random state and its own BatchNorm
  statistics, which are averaged across streams at each evaluation.
* `--stop-step N`: stop after update N; the learning-rate schedule follows `--steps`.
* `--deterministic 1` (default): `cudnn.deterministic=True`, `cudnn.benchmark=False`.
  On a GB200 this costs no measurable speed. `DETERMINISTIC=0` turns it off.

All seeds are fixed (table above; `PYTHONHASHSEED=0`). GPU kernels are not all
deterministic, so repeated runs give close but not bit-identical weights.

## Running the chains in parallel

The nine stages form five independent chains. `train.sh <group>` runs one of them, so they
can run as five single-GPU jobs sharing one `$WORK`; `train.sh assemble` then builds
`$OUT/main` once all five have finished. Without an argument (or with `all`) everything
runs in order in one job. Finished stages leave `$WORK/stages/<run>/DONE` and are skipped
when a job is started again.

| Group | Stages | Produces | Time on one GB200 |
|---|---|---|---|
| `dinov2` | 1, 2, 3 | `v2_all_last.pt`, `v2_large_1000.pt` | 67 min |
| `strong` | 5 | `v2_strong_8000.pt` | 51 min |
| `fresh` | 4 | `v2_fresh_average.pt` | 55 min |
| `sat` | 6, 7 | `sat_context_all_2000.pt` | 62 min |
| `uper` | 8, 9 | `v2_uper_late_all_2000.pt` | 71 min |
| `assemble` | — | `$OUT/main` | < 1 min |

## Resources

Measured on NVIDIA GB200 GPUs (one per job), deterministic cuDNN settings:

- Training: about 5.1 GPU-hours in total; with the five groups as parallel jobs, about
  1 h 40 min of wall-clock time including inference on the test tiles.
- Peak GPU memory: 32–45 GB depending on the stage (45 GB in stage 5).
- Disk for `$WORK`: about 34 GB.
- Inference on 500 test tiles: about 19 minutes on one GPU, peak GPU memory about 13 GB.
- Test mIoU of the resulting model: 0.7173.

`SMOKE=1` runs every stage for `SMOKE_STEPS` updates (default 4) with one evaluation, to
test the whole chain quickly.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/oem-full) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), following the license of the OpenEarthMap data. Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
