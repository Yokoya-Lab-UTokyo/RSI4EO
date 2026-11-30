[English](README.md) | [简体中文](README_zh.md)

# BRIGHT building damage from 14 labelled pairs — training from scratch

`train.sh` trains the three networks of the final BRIGHT damage-mapping pipeline (background,
intact, damaged, destroyed) on **one GPU** from 14 labelled optical/SAR pairs, 2,904 unlabelled
pairs and public pretrained backbones, and assembles the inference package `$OUT/main/` (entry
point `run.sh <input_dir> <output_dir>`).

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/bright-few/`](../../tasks/bright-few), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Inputs

| What | Where |
|---|---|
| 14 labelled pairs, 2,904 unlabelled pairs | `/app/data/train`, `/app/data/unlabeled` |
| DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L | `/opt/checkpoints/hf/` |
| ImageNet ResNet-18/34, Swin-T | `/opt/checkpoints/` |
| Writable cache (unlabelled array and per-round probability arrays, 12 GB each) | `/app/cache/` |

## Run

```bash
RECIPE=$PWD WORK=/path/to/scratch OUT=/path/to/output CUDA_VISIBLE_DEVICES=0 bash train.sh
# quick end-to-end check of the chain (two steps per run, eight pairs per labelling pass,
# cached probabilities replaced by one-hot maps of the labelled pairs):
SMOKE_TEST=1 RECIPE=$PWD WORK=... OUT=... bash train.sh
```

Every script keeps its own fixed seed and sets `cudnn.deterministic=True`; see Run-to-run
variation for the differences between runs. A finished step is skipped when `train.sh` is started again with
the same `WORK`.

## Method

- **Dense student** (`code/train_semi.py`): frozen DINOv3 ViT-L/16 SAT-493M optical features, trained optical ResNet-18
  and SAR encoder (ResNet, later Swin-T), learned multiscale damage decoder. Each round it trains on
  the labelled pairs and on the probabilities of that round's teacher (confidence threshold,
  hierarchical building/damage targets in later rounds).
- **Localizer** (`code/train_localizer.py`): DINOv2 optical building detector, trained once in
  round 2 and reused by every later teacher.
- **Building-level classifier** (`code/train_objects.py`): pools paired optical/SAR DINOv2 features
  and CNN features over each predicted building and its surroundings. Its SAR transformer is a
  DINOv2 copy aligned to the optical one on the unlabelled pairs (`code/pretrain_dino_sar.py`,
  6,000 steps); the final weights average three runs (0.25 / 0.25 / 0.5).
- **Teachers** (`configs/teacher_round1..10.json`, `code/predict_advanced.py`): ensembles with flips
  and rotations, optional scales, class weights, the localizer for building presence and the
  building-level classifier for damage grade.

The first self-training runs (round 1 and 2) use the code version they were developed with, in
`stages/semi_*/`; everything else uses `code/`. Runs stop after the last snapshot that a later step
reads; the learning-rate schedule depends only on `--iters` / `--schedule-iters`, so earlier steps
are unchanged.

## Inference package

`infer/`: `run.sh`, `predict_advanced.py`, `advanced_data.py`, `advanced_model.py`,
`object_model.py`, `expected_sar.py`, `pipeline.json`, plus `weights/semi_v3_context_v10_500.pt`,
`weights/localizer_v2_6000.pt`, `weights/objects_v2_swa_final.pt`.

## Run-to-run variation

Training on GPU is not bit-wise deterministic. The pipeline starts from 14 labelled pairs and runs
ten rounds of self-training, which amplifies small numerical differences, so retraining with this
recipe can give a somewhat different score, mainly in how buildings are split into the three
damage levels.

## Time and memory (one GB200 GPU)

| Part | Hours |
|---|---|
| Training runs | 3.9 |
| Labelling passes (ten rounds over the unlabelled pairs) | 5.6 |
| Caches, statistics, averaging | 0.1 |

Total 9.6 GPU-hours; peak GPU memory 23 GB. The labelling passes can be split across GPUs
(`--rank r --world n` of `code/predict_advanced.py`; each pair is predicted independently).

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/bright-few) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), following the license of the BRIGHT data. Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
