[English](README.md) | [简体中文](README_zh.md)

# pastis-few: training

Trains, on one GPU, the four-network ensemble for 19-class crop-type segmentation of Sentinel-2
time series (PASTIS layout) from 20 labelled series and 1,435 unlabelled series, and writes the
inference pipeline to `$OUT/main` (`run.sh` -> `runtime_218/run.sh` -> `infer.py`). The trained
weights and the inference code are also on Hugging Face (`pastis-few/` folder).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/pastis-few/`](../../tasks/pastis-few), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Data and pretrained weights

| Path in the container | Content |
|---|---|
| `/app/data/train/inputs/S2_<id>.npy`, `metadata.json` | 1,455 series (int16, `T × 10 × 128 × 128`); acquisition dates per series |
| `/app/data/train/labels/<id>.png` | labels of 20 series (class indices 0–18) |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m` | DINOv3 ViT-L/16 pretrained on SAT-493M (Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m`), used by one intermediate model |
| `/app/cache`, `/app/pseudo` | writable folders for feature caches and pseudo-labels (fixed paths in the code; mount folders under `$WORK` there, as listed in `binds.txt`, e.g. `docker run -v $WORK/cache:/app/cache`) |

Python 3.12 with PyTorch 2.14.1 (CUDA 13.0), NumPy, SciPy, scikit-image, transformers and Pillow.

## Pipeline

`tools/stages.py` lists 71 stages in dependency order: 38 training runs, 12 pseudo-label sets,
4 graph-smoothed label sets, 5 feature and embedding caches, 11 weight initialisations and label
mixes, and 1 folder alias.

1. Feature caches of all series; two seasonal networks and a U-TAE network on the 20 labelled series.
2. Rounds of pseudo-labelling: an ensemble (`configs/teacher*.json`) labels all series; new networks
   are trained on the labelled series together with the pseudo-labelled ones (confidence threshold,
   CutMix/ClassMix, temperature); their predictions form the next ensemble.
3. Self-supervised pretraining of temporal encoders (widths 32 to 192) on all series, followed by
   supervised and semi-supervised fitting.
4. Graph smoothing of pseudo-labels over superpixel segments and learned embeddings.
5. The four networks of the inference ensemble (widths 144, 192 and 96, and a hybrid model).

Every command and step count is a fixed hyperparameter in `tools/stages.py`, and the random seed of
every stage is fixed in `configs/seeds.json`; where a later
stage uses a checkpoint from the middle of a run, the run saves that step and stops there (the
learning-rate schedule still follows the full `--steps`). Ensemble members, ensemble weights and
per-class scales are fixed in `configs/` and `infer/runtime_218/inference.json`.

Each stage runs a specific version of the training scripts: `code/versions/<file>/<version>.py` holds
these versions, `code/epochs.json` maps the code version of each stage to its files and
`code/MANIFEST.tsv` lists their sha256. `steps/` holds the short initialisation and label-mixing scripts.

## Running

```
OUT=<output folder> WORK=<work folder> bash train.sh                  # all stages in one job, then assembly
SMOKE_TEST=1 OUT=... WORK=... bash train.sh                          # short test: 20 steps per stage, 40 series
```

`$WORK` keeps caches, pseudo-labels, checkpoints and logs (`logs/repro_<stage>.log`). A finished
stage leaves `$WORK/done/<stage>` and is skipped when the run is restarted.
Variables: `TRAIN_SEED` (random seed for weight initialisation and data sampling, default 20261125),
`CUDNN_DETERMINISTIC` (1: `cudnn.deterministic=True`, `cudnn.benchmark=False`, the default),
`STRICT_DETERMINISTIC` (1, the default: `torch.use_deterministic_algorithms(True)` and a deterministic
form of the cross-entropy loss, so that two runs on the same hardware give byte-identical checkpoints;
this changes how the computation is carried out, not the model: architecture, loss formula and
hyperparameters are unchanged; 0: the cuDNN settings only),
`TRAIN_SEEDS_FILE` (per-stage seeds, default `configs/seeds.json`; a stage listed there uses its seed
instead of `TRAIN_SEED`),
`SMOKE_STEPS` (training steps per stage when `SMOKE_TEST=1`, default 20).

### Parallel jobs

`bash train.sh <group>` runs one group of `GROUPS` in `tools/stages.py`, as its own single-GPU job on
a shared `$WORK`, after the groups it depends on (it refuses to start otherwise); `final` also
assembles `$OUT/main`. Every stage reads the same inputs as in a single job, so the results do not
depend on the split.

| Group | Starts after | Stages | Time (1 NVIDIA GB200) |
|---|---|---|---|
| `caches` | – | feature and raw-series caches | 1 min |
| `pretrain_a` | caches | pretraining and supervised fitting, widths 32 and 96 | 1.5 h |
| `pretrain_b` | caches | the same for widths 144 and 192 | 2.5 h |
| `round1` | caches | first label rounds up to the third pseudo-label set | 1.3 h |
| `round2` | caches, pretrain_a, round1 | fourth to sixth pseudo-label sets and their networks | 2.2 h |
| `round3` | caches, pretrain_a, round1, round2 | transformer networks, graph-smoothed labels, eleventh label set | 1.7 h |
| `graph_branch` | caches, round2, round3 | hybrid model, second graph round, thirteenth label set | 58 min |
| `width192_branch` | pretrain_b, round3 | width-192 network | 53 min |
| `width144_branch` | caches, pretrain_b, round3 | width-144 networks | 1.0 h |
| `final` | caches, graph_branch, width192_branch, width144_branch | last networks, fourteenth label set, assembly | 1.5 h |

## Time and memory (NVIDIA GB200, one GPU per job)

| | |
|---|---|
| GPU hours in total (all 71 stages) | 13.5 |
| Wall clock with the ten groups as parallel jobs (longest chain: caches → pretrain_a → round2 → round3 → width144_branch → final) | 7.9 h |
| Peak GPU memory | 26.2 GiB allocated / 28.5 GiB reserved by PyTorch (largest stages: the width-144 and width-192 networks and the hybrid model); up to 33 GiB on the device |
| Disk (`$WORK`: caches, pseudo-labels, checkpoints) | about 120 GB |

Test mIoU of the trained pipeline: 0.4925 (19 classes; 0.5013 reported in the paper).

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/pastis-few) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
