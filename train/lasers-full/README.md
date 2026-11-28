[English](README.md) | [简体中文](README_zh.md)

# LaSeRS reasoning segmentation (full training labels): training code

Trains every learned component of the LaSeRS segmentation pipeline (Qwen3-VL LoRA grounders,
a category segmenter, SAM 2.1 decoders, crop classifiers and a query router) on the LaSeRS
training split, stage by stage, and assembles the inference pipeline in `$OUT/main`.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/lasers-full/`](../../tasks/lasers-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

## Data and base models

* LaSeRS training split, at `/app/data/train` (create the path or a symbolic link):
  `images/`, `queries.json` (23,939 queries), `annotations.json` (per query: the target categories
  in order with their boxes) and `labels/<id>_<k>.png` (the k-th target mask of each query).
* Base models at `/opt/checkpoints/hf/<name>`:
  [`Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
  [`Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct),
  [`sam2.1-hiera-large`](https://huggingface.co/facebook/sam2.1-hiera-large),
  [`dinov3-vitl16-pretrain-sat493m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m),
  [`dinov2-large`](https://huggingface.co/facebook/dinov2-large); torchvision's ImageNet ResNet-18
  weights (`IMAGENET1K_V1`, in the torch cache) for the segmenter's detail branch.

Requirements: PyTorch with CUDA, torchvision, `transformers` with Qwen3-VL and SAM 2 support,
`peft`, scikit-learn, joblib, OpenCV, Pillow.

## Run

```
OUT=/path/out WORK=/path/work bash train.sh        # all stages on one GPU, then builds $OUT/main
SMOKE_TEST=1 OUT=... WORK=... bash train.sh        # every stage for a few batches, to check the chain
$OUT/main/run.sh <input_dir> <output_dir>          # inference
```

The stages run in `/app/methods/main`, which must be `$WORK/main` (for example a symbolic link);
their outputs go to `/app/methods/main/artifacts`. A finished stage is recorded in
`$WORK/done/<stage>` and skipped when `train.sh` is started again.

## Stages

`configs/stages.tsv` lists the 22 stages and their exact command lines; `train.sh` describes each
one. Each stage runs its own scripts (`stages/<stage>/*.py`) through `tools/stage_run.py`, which
seeds Python, NumPy and PyTorch with a fixed seed, turns on deterministic cuDNN and applies the
stage's stopping rule; each training script also sets its own fixed seed.

* `01_prepare`, `01b_repair_boxes`: derived training records and a local holdout of 500 image
  groups (fixed seed); malformed boxes in the records are replaced by the bounding box of the
  label mask.
* Category segmenter (`02`, `16`): DINOv3-SAT ViT-L/16 encoder with a ResNet-18 detail branch,
  768 px; `02` trains on 3 x 8 images per step (gradient accumulation on one GPU) and keeps the
  epoch that scores best on the local holdout; `16` continues on all training queries.
* Qwen3-VL grounders (`03`, `04`, `07`, `10`, `13`, `20` for 4B; `06`, `08`, `11`, `17` for 8B): LoRA
  fine-tuning to return the requested categories in order with their boxes as JSON, first at
  768 px, then at 1024 px with upscaling and a categories-first output; the 8B chain also tunes
  the vision tower at a low learning rate; the last stage of each chain uses all training queries.
* SAM 2.1 (`05`, `09`, `15`): decoder with a category embedding, then with the image encoder tuned;
  `18`, `19`: SAM decoders prompted with the segmenter's mask as a prior.
* Crop classifiers (`12`, `14`): DINOv2-L classifiers of fine aircraft, ship and vehicle types.
* `21_query_kind`: TF-IDF + logistic-regression router between explicit and implicit queries.

## Running the stages in parallel

`configs/parts.json` groups the stages into parts that run as separate one-GPU jobs sharing `WORK`
(and `/app/methods/main`); a part starts once the parts in its `after` list have finished:

```
TRAIN_STAGE=<part> OUT=... WORK=... bash train.sh      # one part
TRAIN_STAGE=assemble OUT=... WORK=... bash train.sh    # after all parts: build $OUT/main
```

| Part | After | Stages | Measured time (one GPU) | Peak GPU memory |
|---|---|---|---|---|
| `prep` | | 2 | 22 s | |
| `seg` | `prep` | 2 | 2.5 h | 31 GB |
| `sam` | `prep` | 3 | 1.3 h | 48 GB |
| `qwen4` | `prep` | 6 | 5.2 h | 104 GB |
| `qwen8` | `prep` | 4 | 3.6 h | 134 GB |
| `crop` | `prep` | 3 | 0.2 h | 19 GB |
| `prior` | `seg`, `sam` | 2 | 0.3 h | 7 GB |

Times and memory were measured on one NVIDIA GB200 (186 GB); memory was sampled every 5 minutes, so short parts may be under-reported.

On GPUs with less than 100 GiB of memory (for example an 80 GB H100), stages 03, 04, 07, 08 and 11 turn on gradient checkpointing automatically so that they fit; this does not change the computation (per-step losses are identical in deterministic mode), but these stages take about 50–80% longer. Set `GRAD_CHECKPOINT=1` or `GRAD_CHECKPOINT=0` to force it on or off.

Run one after another on one GPU, all parts take about 13.1 GPU-hours (47,170 s). With one GPU per part the longest
chain (`prep` then `qwen4`, about 5.2 h) sets the wall time.

## Result

| | gIoU (test split: 1,158 queries on 1,070 images) |
|---|---|
| Pipeline trained with this code | 0.7967 |
| Reported in the paper | 0.7868 |

Single-GPU inference on the test split: about 2.3 h (8,104 s), peak GPU memory about 44 GB (measured on 80 training queries) (one NVIDIA GB200).

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/lasers-full) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
