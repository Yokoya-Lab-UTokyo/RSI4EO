[English](README.md) | [简体中文](README_zh.md)

# Open-Canopy canopy height (full labels): training

`train.sh` trains, on **one GPU**, the four networks behind the final three-network
height-regression ensemble and assembles the inference package in `$OUT/main` (`run.sh`,
inference code, `configs/inference.json`, the three weight files). Inputs are SPOT 6-7 four-band
tiles (red, green, blue, near infrared, 1.5 m); outputs are uint16 height maps in decimetres.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/ocanopy-full/`](../../tasks/ocanopy-full), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

```sh
OUT=/path/to/output WORK=/path/to/scratch bash train.sh      # all stages, in order
SMOKE_TEST=1 OUT=... WORK=... bash train.sh                   # short end-to-end test (60 steps per run)
bash $OUT/main/run.sh <input_dir> <output_dir>                # inference
```

`train.sh` skips runs whose `weights/<run>.done` marker exists in `$WORK`, so an interrupted
training can be resumed by calling it again with the same `WORK`.

## Inputs

The paths are fixed in the code:

| Path | Content | Source |
|---|---|---|
| `/app/data/train/images/<id>.tif` | 66,339 training tiles, 667 x 667 pixels (1 km x 1 km), 4 bands `uint8` | Open-Canopy training split |
| `/app/data/train/heights/<id>.png` | height map of every tile, 16-bit, decimetres | Open-Canopy (LiDAR HD) |
| `/app/data/train/masks/<id>.png` | scored pixels of each height map (8-bit, non-zero = scored) | Open-Canopy |
| `/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/model.safetensors` | DINOv3 ViT-L/16, SAT-493M | Hugging Face `facebook/dinov3-vitl16-pretrain-sat493m` |
| `/opt/checkpoints/hf/dinov2-large/model.safetensors` | DINOv2 ViT-L/14 | Hugging Face `facebook/dinov2-large` |
| `/opt/checkpoints/torch/hub/checkpoints/resnet50-11ad3fa6.pth`, `resnet18-f37072fd.pth` | ResNet-50 / ResNet-18, ImageNet | torchvision |

Open-Canopy: <https://huggingface.co/datasets/AI4Forest/Open-Canopy> (<https://arxiv.org/abs/2407.09392>).

Software: Python 3, PyTorch with CUDA, torchvision, safetensors, tifffile, OpenCV, NumPy.

## Model and training

`CanopyNet` (`src/canopy_model.py`): a DINOv3 ViT-L/16 or DINOv2 ViT-L/14 encoder whose patch
embedding takes all four bands (the near-infrared filter starts at zero), a ResNet-50 or
ResNet-18 detail branch on the four bands, FPN-style fusion and a full-resolution regression
head (optionally a pixel refiner).

Training (`src/train_canopy.py`): masked L1 on heights in metres, AdamW (weight decay 0.02 on
matrices), layer-wise encoder learning rates, linear warm-up then cosine decay to 8 %, gradient
clipping at 5, an EMA of the weights updated every 5 steps, bf16 autocast, `torch.compile`,
cuDNN in deterministic mode. Each optimiser step uses 4 micro-batches with gradient
accumulation, normalised by the valid-pixel count of the whole step (equivalent to 4-GPU data
parallelism); batch-norm statistics are kept per micro-batch slot and averaged before every
evaluation. Random crops (seeded per sample) with D4 rotations/flips and a small colour jitter.

A fixed 768-tile holdout is drawn from the training tiles (`make_split`, seed 1729); the other
65,571 tiles train every network. Every 2,000 steps the model and its EMA are evaluated on the
holdout, and the better of the two is kept as `weights/<run>_best.pt` when it improves.

The final pipeline averages the stage 2, 3 and 4 networks over several test-time views with
fixed weights and applies a fixed affine correction (`infer/configs/inference.json`).

## Stages

| # | Run | Architecture | Init | Steps | Crop | Micro-batch (x 4) | Seed |
|---|---|---|---|---|---|---|---|
| 1 | `dinov3_r50` | DINOv3 + ResNet-50, full-resolution head | pretrained encoders | 40,000 | 448 | 32 | 73 |
| 2 | `dinov3_r50_hr` | same, float32 output head | best of 1 | 14,000 | 640 | 16 | 73 |
| 3 | `dinov2_r18` | DINOv2 + ResNet-18, pixel refiner | pretrained encoders | 40,000 | 560 | 16 | 117 |
| 4 | `dinov2_r18_hr` | same | best of 3 | 14,000 | 672 | 16 | 117 |

Learning rates (head / encoder / ResNet) and warm-up steps: stage 1 6e-4 / 6e-5 / 3e-4, 750;
stage 2 1.8e-4 / 8e-6 / 6e-5, 500; stage 3 4e-4 / 3e-5 / 1.5e-4, 750; stage 4
1.2e-4 / 6e-6 / 4e-5, 500. The seed is the random seed for weight initialisation and data
sampling.

## Running the two chains in parallel

Stages 1-2 and stages 3-4 are independent. `train.sh` takes an optional group argument, so the
work can be split into three single-GPU jobs that share one `WORK` and `OUT`:

```sh
bash train.sh dinov3      # stages 1-2   } in parallel
bash train.sh dinov2      # stages 3-4   }
bash train.sh assemble    # after both: writes $OUT/main
```

## Cost on one GPU (NVIDIA GB200)

| Group | Run | Wall time | Peak GPU memory |
|---|---|---|---|
| `dinov3` | `dinov3_r50` | 5.6 h | 45 GB |
| | `dinov3_r50_hr` | 2.1 h | 46 GB |
| `dinov2` | `dinov2_r18` | 5.0 h | 36 GB |
| | `dinov2_r18_hr` | 2.6 h | 49 GB |
| all | training | 15.4 GPU-hours (about 7.7 h with the two groups in parallel) | |

Inference on the 13,675 test tiles takes about 1.25 h on one GPU with up to about 14 GB of memory.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/ocanopy-full) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
