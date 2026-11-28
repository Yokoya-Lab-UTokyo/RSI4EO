[English](README.md) | [简体中文](README_zh.md)

# SEVIR VIL nowcasting: training the 11-network ensemble from scratch

Input: 13 past VIL frames (`uint8`, 384 x 384). Output: the next 12 frames (5 to 60 minutes ahead).
All networks are trained from random initialization on the training events only (no pretrained
weights, no external data).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/sevir-full/`](../../tasks/sevir-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Data

The SEVIR dataset (Veillette et al., NeurIPS 2020; public on the AWS Open Data registry), VIL type,
events from June 2017 to December 2018 (11,906 events). The code reads them from `/app/data/train`
(create the path or a symbolic link):

```
/app/data/train/events/<event>.npy   one event: 49 frames 5 minutes apart, uint8, shape (49, 384, 384)
/app/data/train/events.csv           per event, in time order: start time (UTC), storm or random, latitude, longitude
```

## Run

```
OUT=/path/out WORK=/path/work bash train.sh        # all stages on one GPU, then builds $OUT/main
SMOKE_TEST=1 OUT=... WORK=... bash train.sh        # every stage for a few steps, to check the chain
$OUT/main/run.sh /path/to/inputs /path/to/out      # inference (absolute paths)
```

`train.sh` can be started again after an interruption: finished stages are skipped and the running
stage continues from its last checkpoint (written every 1000 steps). `$OUT/main` receives the
inference code from `infer/`, `inference.json` and the 11 weight files. Requirements: PyTorch 2.x
with CUDA, NumPy, OpenCV.

## What is trained

`configs/stages.json` lists 32 stages in dependency order. Each stage runs `src/train_nowcast.py`
with fixed arguments and seed and trains until `stop_step` (the cosine learning-rate schedule follows
`--steps`). It passes on either the EMA or raw weights at a fixed step, or the EMA weights that
scored best on the local holdout days (scored every 2000 steps and at the last step on the first 64
batches of a fixed holdout subset; criterion: mean over thresholds of the CSI at the best
probability cutoff per threshold).

* Data files: `src/make_split.py` holds out one random complete day per month (seed 1729) as a fixed
  local holdout; `src/event_stats.py` computes per-event exceedance frequencies used for
  intensity-weighted sampling. Their expected SHA-256 values are in `configs/data_files.json`.
* Network families (`src/nowcast.py` and the model files): residual U-Nets with optical-flow inputs,
  motion-aligned history and global attention; an advective model with a shared motion-warped
  decoder; SimVP-style temporal translators; widened variants initialized by function-preserving
  channel expansion of a trained parent.
* Each network predicts exceedance probabilities at the six VIL thresholds (16, 74, 133, 160, 181,
  219) for every lead time, trained with weighted BCE, Dice-type overlap terms and auxiliary
  intensity/motion losses, random 25-frame windows, rotation/flip/scale augmentation and EMA.
* Chains (parent -> child): e.g. `direct_c -> balanced_f -> balanced_k -> direct_x`,
  `motion_d -> temporal_h -> storm_r -> storm_ag`, `motion_a -> advective_i -> advective_t -> short_z`,
  `motion_a -> aligned_g -> attention_l -> wide_aa -> wide_ac`, `simvp_smoke -> simvp_o -> simvp_u -> heavy_ah`,
  `simvp_o -> wide_ab / wide_ae`. Nine of the final networks are then fine-tuned for 20k steps on all
  events including the holdout days (`--all-data`).

The final ensemble (`infer/inference.json`) combines 11 networks with fixed per-lead/per-threshold
weights and linear logit calibration, averages eight flip/rotation views, applies mild spatial
smoothing and converts probabilities to VIL levels with fixed per-lead cutoffs.

## Running the stages in parallel

`configs/parts.json` groups the stages into 8 parts. Parts run as separate one-GPU jobs that share
`WORK`; a part starts once the parts in its `after` list have finished. A last call builds
`$OUT/main`:

```
TRAIN_STAGE=<part> OUT=... WORK=... bash train.sh      # one part
TRAIN_STAGE=assemble OUT=... WORK=... bash train.sh    # after all parts: build $OUT/main
```

| Part | After | Stages | Measured time (one GPU) | Peak GPU memory |
|---|---|---|---|---|
| `direct` | | 5 | 3.5 h | 23 GB |
| `storm` | | 6 | 5.2 h | 21 GB |
| `motion` | | 1 | 0.8 h | 16 GB |
| `advective` | `motion` | 5 | 4.1 h | 24 GB |
| `wide` | `motion` | 6 | 5.1 h | 23 GB |
| `simvp` | | 2 | 2.6 h | 29 GB |
| `simvp_u` | `simvp` | 4 | 2.8 h | 32 GB |
| `simvp_w` | `simvp` | 3 | 3.6 h | 62 GB |

Times and memory were measured on one NVIDIA GB200 (memory sampled every 5 minutes).

Run one after another on one GPU, all parts take about 27.7 GPU-hours (99,844 s). With one GPU per part the longest
chain (`simvp` then `simvp_w`, about 6.2 h) sets the wall time.

## Determinism

Every stage seeds Python, NumPy and PyTorch (CPU and CUDA) and the data loader; training windows are
drawn from a NumPy generator keyed by (seed, sample index). cuDNN runs in deterministic mode
(`TRAIN_DETERMINISTIC=0` restores autotuning). Some CUDA kernels (e.g. `grid_sample` backward) remain
non-deterministic, so runs agree closely but not bit for bit.

## Result

| | CSI-M (test split: 12,159 samples from 4,053 events of June to November 2019) |
|---|---|
| Ensemble trained with this code | 0.4760 |
| Reported in the paper | 0.4761 |

Single-GPU inference on the test split: about 46 min (2,778 s), peak GPU memory about 15 GB (one NVIDIA GB200).

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/sevir-full) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Other pretrained models and the datasets keep their own licenses.
