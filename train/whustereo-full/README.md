[English](README.md) | [简体中文](README_zh.md)

# WHU-Stereo disparity (1,220 labelled pairs): training

`train.sh` trains, on **one GPU**, every network that the final pipeline depends on (six stereo
networks, two per-pair offset networks and the fusion head, plus the intermediate networks and
prediction caches they are built from) and assembles the inference package in `$OUT/main`
(`run.sh`, inference code, `inference.json`, nine weight files). Inputs are Gaofen-7 epipolar
stereo pairs (single-band `uint16`, 1024 x 1024); outputs are `float32` disparity maps of the
left image.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/whustereo-full/`](../../tasks/whustereo-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh      # all stages, in order (~35 GPU hours)
# -> $OUT/main/run.sh <input_dir> <output_dir>
```

## Inputs

The paths are fixed in the code (the working directory is `/app/methods/main`):

| Path | Content | Source |
|---|---|---|
| `/app/data/train/inputs/left/<id>.tif`, `/app/data/train/inputs/right/<id>.tif` | 1,220 training pairs | WHU-Stereo training split |
| `/app/data/train/labels/<id>.tif` | disparity of the left image (`float32`, -999 where there is no reference) | WHU-Stereo |
| `/app/data/train/cities.json` | `{id: city}` for the training pairs; used to balance sampling and to stratify the hold-out | WHU-Stereo |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/` | DINOv3 ViT-L/16, SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/hf/dinov2-large/` | DINOv2 ViT-L/14 | Hugging Face `facebook/dinov2-large` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth`, `resnet34-b627a593.pth` | ResNet-18 / ResNet-34, ImageNet | torchvision |

WHU-Stereo: "WHU-Stereo: A Challenging Benchmark for Stereo Matching of High-Resolution Satellite
Images", IEEE Transactions on Geoscience and Remote Sensing 61, 2023, doi:10.1109/TGRS.2023.3245205.

Software: Python 3, PyTorch with CUDA, torchvision, `transformers` with DINOv3 support, OpenCV,
tifffile, NumPy. Intermediate caches (training-set predictions of the stereo networks, about
0.2 TB) are written under `/app/<name>` and kept in `$WORK/app`.

## Layout

| Path | Content |
|---|---|
| `train.sh` | All stages, their prerequisites and the groups for parallel jobs |
| `src/runs.json` | The 26 data-parallel training runs: script, arguments, seed, kept checkpoint steps, step clock |
| `src/launch.py` | Runs one entry of `runs.json` on one GPU |
| `src/ddp1.py` | Executes a script written for `torchrun --nproc_per_node=4` on one GPU (below) |
| `src/versions/`, `src/versions.tsv`, `src/materialize.py` | Code versions; each stage puts the version of its code time into the working directory |
| `src/configs/` | Inference and prediction-cache configurations used by the stages |
| `src/make_local_val.py`, `src/ck.py` | Hold-out split; checkpoint helpers |
| `infer/` | The inference package copied to `$OUT/main` |

## Training on one GPU

The stereo networks and fusion heads are trained by scripts written for 4-GPU data-parallel
training (`torchrun`, per-GPU batch `batch`). `src/ddp1.py` runs them unchanged on one GPU: each
step loads the samples of all four ranks (same `DistributedSampler` permutation), runs them as
four activation-checkpointed micro-batches of the per-GPU size, and updates BatchNorm running
statistics from the first micro-batch only (as DDP's rank-0 buffer broadcast). The effective
batch, learning rates and step counts are those of the 4-GPU setting.

Several training scripts use a time-based learning-rate schedule and a time limit
(`max_seconds`). Inside the training script, `time.time()` reads a step clock: a table of elapsed
seconds per step (`clock` in `runs.json`). The schedule and the end step are therefore the same on
any hardware; runs that end at their time limit end at `stop_step`.

Later stages use fixed checkpoint steps (`keep` in `runs.json`, written as
`weights/<run>.s<step>.pt`); a run stops after its last kept step (`stop_after`) when the later
steps are never used. A 60-pair hold-out is drawn from the training pairs
(`src/make_local_val.py`, stratified by city, NumPy seed 2026); it only produces log lines, and
the runs marked `all_data` train on all 1,220 pairs.

## Stages and groups

The 43 stages and their prerequisites are listed in `train.sh` (`deps()`). Every stage writes
`$WORK/done/<stage>.done` and is skipped when it exists. For parallel execution the stages are
grouped into 18 groups plus `assemble`; each group is one single-GPU job, started when the
groups in the "After" column are done, all sharing the same `$WORK`:

```sh
TRAIN_STAGE=<group> bash train.sh     # or: bash train.sh <group>
bash train.sh assemble                # after all groups
```

Measured on one NVIDIA GB200 per group (peak memory sampled every 5 minutes):

| Group | Stages | After | Time (h) | Peak GPU memory (GB) |
|---|---|---|---|---|
| `prep` | `init`, `alignment` (per-pair label alignment), `dino_cache`, `dinov2_cache` (frozen features), `classical_cache` (SGBM) | - | 0.17 | 1.8 |
| `cnn` | `stereo_a` (ResNet-18 stereo network), `calib_v1` (first offset network) | `prep` | 5.64 | 6.0 |
| `dino` | `stereo_dino` (ResNet-18 + DINOv3), `dino_late` | `prep` | 5.37 | 6.1 |
| `aligned` | `stereo_aligned` (ResNet-34, aligned labels) | `prep` | 4.11 | 8.4 |
| `full` | `stereo_full` (full-image training) | `aligned` | 2.44 | 15.8 |
| `legacy` | `teacher_dino_v2`, `stereo_legacy_all`, `legacy_all_cache` | `dino` | 1.12 | 8.3 |
| `adino` | `stereo_aligned_dino`, `stereo_dino3_fine` | `aligned`, `dino` | 2.21 | 10.6 |
| `adinov2` | `stereo_aligned_dinov2`, `stereo_dino2_fine` | `aligned`, `dino` | 1.70 | 10.6 |
| `cnnall` | `stereo_cnn_all`, `cnn_all_cache` | `cnn` | 1.25 | 8.0 |
| `heads` | first fusion heads: `aligned_base`, `refine_v1`, `refinement`, `teachers_v2`, `refinement_v2`, `dino_relative`, `distribution`, `distribution_three`, `distribution_full`, `distribution_capacity` | `cnn`, `legacy`, `aligned` | 2.86 | 10.6 |
| `finfull` | `stereo_final_full` | `full` | 1.01 | 15.1 |
| `findino2` | `stereo_final_dino2` | `adinov2` | 1.43 | 15.6 |
| `findino3` | `stereo_final_dino3` | `adino` | 1.43 | 15.6 |
| `wide` | `stereo_wide` (48-channel network widened from `stereo_dino3_fine`) | `adino` | 1.05 | 12.1 |
| `finwide` | `stereo_final_wide` | `wide` | 1.18 | 19.9 |
| `v3a` | `teachers_v3` (training-set predictions and offset networks) | `cnn`, `legacy`, `adino`, `adinov2`, `full` | 0.31 | 3.7 |
| `v3b` | `distribution_v3_matching`, `v3_all`, `distribution_v3_sgm`, `extra_wide`, `extra_wide_all` | `v3a`, `heads`, `cnnall`, `wide` | 1.33 | 12.1 |
| `final` | `final_teachers` (predictions and offset networks of the six final networks), `final_head` | `v3b`, `legacy`, `finwide`, `findino3`, `findino2`, `finfull` | 0.73 | 12.1 |
| `assemble` | copies the pipeline to `$OUT/main` | `final` | < 0.01 | - |

Total 35.3 GPU hours; with the groups as parallel jobs the longest chain is about 12 hours.
Inference with the assembled package on the 415 test pairs takes 671 s on one GPU (about 8 GB).

The fusion head is trained as one chain: each head starts from the previous one
(`resume` in `runs.json`), and heads that add input channels or width start from the previous
head with the new weights set to zero (`expand_refiner.py`), so that their initial output is
unchanged. The prediction caches a head reads are the training-set predictions of the stereo
networks of that generation, corrected by their offset networks.

## Seeds

Every training run has a fixed random seed for weight initialisation, data sampling and
augmentation (`seed` in `runs.json`); the offset networks take theirs from the command line in
`train.sh` (or the script default). `src/ddp1.py` turns on PyTorch's deterministic algorithms
(`DETERMINISTIC=1`, the default; operations without a deterministic version only warn), so
results still vary slightly between GPUs and library versions.

## Smoke test

`SMOKE_TEST=1` trains on a subset of up to 10 pairs per city for `SMOKE_STEPS` steps per run
(default 4) and 500 steps per offset network, then assembles the package; it checks the whole
chain. Kept checkpoints are copies of the last one.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/whustereo-full) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
