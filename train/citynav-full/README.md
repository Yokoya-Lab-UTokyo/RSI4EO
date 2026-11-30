[English](README.md) | [简体中文](README_zh.md)

# CityNav language-goal aerial navigation, full training data — training from scratch

`train.sh` trains every learned component of the CityNav navigation policy on **one GPU**, from
the 22,001 training episodes (24 scenes) and the public pretrained backbones, then assembles the
inference package in `$OUT/main/` (entry point `run.sh INPUT_DIR OUTPUT_DIR`, see the model card).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/citynav-full/`](../../tasks/citynav-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Layout

| Path | Content |
|---|---|
| `train.sh` | Entry point. Runs the stages below in order. |
| `stages/<stage>/` | The training code of each stage (later stages use extended versions of `train_vlm.py`, `train_mdn.py` and the data code). |
| `tools/seeded_run.py` | Launches one stage with fixed seeds and deterministic cuDNN. |
| `infer/` | Inference code, copied as is into `$OUT/main/`. |

## Inputs

| What | Where |
|---|---|
| Training split (episodes, scene rasters, object annotations) | `/app/data/train/` |
| Qwen3-VL-2B/4B/8B-Instruct, DINOv3 ViT-L/16 SAT-493M | `/opt/checkpoints/hf/` |
| CityNav simulator and geometry package | `/opt/citynav/` |
| Writable cache directory | `/app/cache/` |

## Usage

```
RECIPE=$PWD WORK=/path/to/scratch OUT=/path/to/out CUDA_VISIBLE_DEVICES=0 bash train.sh
SMOKE_TEST=1 RECIPE=$PWD WORK=... OUT=... bash train.sh      # few items and steps per stage: checks the chain
```

Stage scripts set their own seeds where they have one; everything else is seeded with
`TRAIN_SEED` (default 20261124). cuDNN runs in deterministic mode.

## Stages

| # | Stage | Code | Output |
|---|---|---|---|
| 1 | Geometry, landmark and detection maps; Qwen3-VL-2B language features (3 shards) | `01_features` | `/app/cache/geometry_*.npz`, `text_*.npz` |
| 2 | Spatial prior on the 20 scenes outside a 4-scene split (30 epochs), and on all 24 scenes (25 epochs) | `02_prior` | `prior_disjoint.pt`, `prior_all.pt` |
| 3 | Prior maps of the training episodes from the scene-disjoint prior | `03_prior_cache` | `/app/cache/prior_*.npy` |
| 4 | DINOv3 features of the scene rasters | `04_vision_features` | `/app/cache/vision_*.npy` |
| 5 | Visual refiner, all scenes, 16 epochs | `05_visual_refiner` | `visual_masked_all.pt` |
| 6 | Qwen3-VL-4B LoRA localizer, scene-disjoint, 3 epochs, effective batch 16 | `06_vlm4` | `vlm4_disjoint_epoch1` |
| 7 | Mixture-density head on the 4B encoder, 3 epochs | `07_density_scene_disjoint` | `mdn4_disjoint` |
| 8 | Structured fields of the additional object descriptions (Qwen3-VL-2B, greedy decoding) | `08_extra_descriptions` | `/app/cache/extra_episodes.json` |
| 9 | Density model on all scenes with the additional descriptions, 2 epochs | `09_density_all` | `mdn_all_epoch1` |
| 10 | Density head refit on 1,280-pixel features, 35 epochs | `10_density_head1280` | `mdn_all1_head1280_nll` |
| 11 | 500-step 1,280-pixel fine-tune of encoder and head | `11_density_highres` | `mdn_highres_all500` |
| 12 | Qwen3-VL-8B LoRA coordinate model from the base, all scenes, 3 epochs, effective batch 16 | `12_vlm8` | `vlm8_clean_all_epoch2` |

The package contains `prior.pt` (the all-scene prior), `visual_masked_all.pt`,
`vlm8_clean_all_epoch2/` and `mdn_highres_all500/`, plus the inference code in `infer/`.

## Time and memory (one GB200 GPU)

| Stages | Minutes |
|---|---|
| 1–5 (features, prior, visual refiner) | 8 |
| 6 (4B LoRA) | 83 |
| 7 (density head) | 80 |
| 8 (additional descriptions) | 19 |
| 9 (density, all scenes) | 78 |
| 10 (head refit) | 23 |
| 11 (1,280-pixel fine-tune) | 17 |
| 12 (8B LoRA) | 103 |

Total 6.8 GPU-hours. Peak GPU memory 102 GB (stage 6).

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/citynav-full) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), following the license of the SensatUrban data, from which the CityNav scenes are rendered. Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
