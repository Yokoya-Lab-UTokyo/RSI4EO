[English](README.md) | [简体中文](README_zh.md)

# HRSID ship instance segmentation from 36 annotated images: training

Ship detection and instance segmentation in SAR images (HRSID: 800 x 800 pixel chips from
Sentinel-1B, TerraSAR-X and TanDEM-X scenes, 0.5-3 m per pixel, 8-bit JPEG with the SAR
intensity in all three channels). Training data: 36 annotated images (109 ships) and a pool of
3,054 unannotated images. Score: COCO mask AP (IoU 0.50:0.95) of the single class `ship`.

> **Environment.** Run the recipe inside the agent image of the task package [`tasks/hrsid-few/`](../../tasks/hrsid-few), which provides the paths below (`/app/data`, `/opt/checkpoints`); [Quick start](../../README.md#2-train-a-model-from-scratch) in the main README shows the commands.

`train.sh` trains the 17 networks of the model on one GPU from the 36 annotated training images,
the unannotated pool and ImageNet / DINOv2 / DINOv3-SAT pretrained encoders, with five rounds of
self-training, and assembles the inference pipeline (code + 17 weight files) in `$OUT/main`.
`$OUT/main/run.sh INPUT_DIR OUTPUT_DIR` then writes one JSON file of instances per image.

## Running

```bash
WORK=/path/to/scratch OUT=/path/to/out bash train.sh [GROUP]   # GROUP from $1 or TRAIN_STAGE, default all
SMOKE_TEST=1 ... bash train.sh [GROUP]   # every training run for SMOKE_TEST_STEPS (300) steps,
                                         # teachers on SMOKE_TEST_IMAGES (8) unannotated images
```

Inputs: `/app/data/train/{images,annotations.json}` (the 36 annotated images, COCO instances file),
`/app/data/unlabeled/images` (the unannotated pool) and the pretrained encoders under
`/opt/checkpoints` (torchvision ResNet-18/34/50/101, `hf/dinov2-large`,
`hf/dinov3-vitl16-pretrain-sat493m`; sources in the model card). Training file names have the
form `<scene>_<a>_<b>_<c>_<d>.jpg`: the source scene, then the two pixel ranges of the scene the
chip was cut from.

All intermediate files live in `$WORK/run` (`$WORK/smoke` with `SMOKE_TEST=1`): `weights/`,
`experiments/` (teacher outputs), `pseudo_round*/` (pseudo masks), `logs/<stage>.log`,
`logs/seconds.tsv` (time per stage) and `done/` (stage markers; finished stages are skipped when
the script is run again).

### Groups

The 51 stages form ten groups that can run as separate single-GPU jobs on the same `WORK`.
A group first checks that every stage it reads from another group has finished (exit code 3
otherwise). Each training run uses one GPU and a fixed seed, so the result does not depend on how
the groups are scheduled.

| Group | Stages | After |
|---|---|---|
| `prep` | round 0 and the round-1 teacher (12 stages) | — |
| `dino1` | `det_dino`, `det_dino_pseudo_ft` | prep |
| `det1` | `det_pseudo1`, `refine_pseudo1`, `average_r1`, `refine_r18_iou` | prep |
| `seg1` | `seg_pseudo_recall`, `center_pseudo`, `refine_r34_iou` | prep |
| `round2` | `teacher2`, `r2_build`, round-2 refiners, quality and boundary models, 3 `trainpred_*` | dino1, det1, seg1 |
| `round3` | `teacher3`, `r3_build`, `r3_precision_build`, `seg_precision3`, `det_dino_precision3` | dino1, det1, seg1 |
| `det2` | `det_pseudo2`, `det_dino2_pseudo2` | det1, round2 |
| `round4` | `teacher4`, `r4_build`, `boundary_dino2_round4` | round2 |
| `teacher5` | `teacher5`, `r5_build` | round3, round4 |
| `final` | round-5 students, `quality_dino2_3`, assembly | teacher5, det2 |

## Pipeline

Each line is one `stage` in `train.sh`, in execution order.

| Round | Stages | Produces |
|---|---|---|
| 0 | `seg_r34`, `det_r50`, `seg_r34_native`, `refine` | U-Net (ResNet-34), Mask R-CNN (ResNet-50), crop refiner, all on the annotated images |
| 1 teacher | `r1_predict_seg`, `r1_predict_det`, `r1_post_refine`, `r1_build_pseudo`, `r1_build_pseudo_recall`, `r1_add_ignore` | `pseudo_round1`, `pseudo_round1_recall`, `pseudo_round1_recall_ignore` |
| 1 students | `det_dino` (two-branch ResNet-50 + DINOv3 detector, initialised from `det_r50_s5000` by `tools/make_dino_init.py`), `det_pseudo1`, `refine_pseudo1`, `seg_pseudo_recall`, `det_dino_pseudo_ft`, `center_pseudo`, `refine_r34_iou`, `average_r1` (checkpoint averages), `refine_r18_iou` | detectors, refiners, centre-point model |
| 2 | `teacher2`, `r2_build`, `det_pseudo2`, `refine_r34_soft2`, `refine_dino2`, `quality_native`, `boundary_r18`, `refine_dino2natural`, `det_dino2_pseudo2` | `pseudo_round2[_known]`, DINO refiners, mask-quality and boundary models |
| 3 | `teacher3`, `r3_build`, `r3_precision_build`, `seg_precision3`, `det_dino_precision3`, `quality_dino2_3` | `pseudo_round3_precision[_raw]` and students |
| 4 | `teacher4`, `r4_build`, `boundary_dino2_round4` | `pseudo_round4_known`, DINOv2 boundary model |
| 5 | `teacher5`, `r5_build`, `det_round5`, `det_dino_round5`, `refine_dino2_round5`, `refine_r34_round5`, `refine_dino_round5`, `seg_round5`, `boundary_dino_round5` | final students |
| — | `trainpred_*` (5 stages, interleaved above) | predictions on the 36 annotated images; the boundary and mask-quality models read them as extra mask shapes |

In the `r*_build` stages the pseudo masks of overlapping unannotated tiles are fused, and labels
are propagated to unannotated tiles that overlap annotated tiles.

Teacher options are in `configs/teacher{3,4,5}_config.json`; the inference options are
`configs/config.json` (three-member ensemble, member weights 1.0 / 0.875 / 0.658, support 0.2,
quality weight 0.25) and `configs/validated_final.json` (the three member pipelines, copied to
`main/profiles/`). Checkpoint steps, thresholds and ensemble weights are fixed values in these
files and in `train.sh`.

## Module versions

Stages use different versions of the shared modules. `configs/stage_code.tsv` lists, for every
stage, the version of each local module it imports (`module=<revision id>`); the files are in
`history/<module>/<revision id>.py` and their SHA-256 in `history/SHA256.tsv`. `train.sh` copies
the versions of a stage into `$WORK/<mode>/code/<stage>/` under their module names and runs the
entry script from there. `infer/` is the inference code copied into `$OUT/main`.

## Determinism

* Random seed for weight initialisation and data sampling: each training script seeds Python,
  NumPy and PyTorch with its own seed (`train_det` 12, `train_seg` 42, `train_refine` 35,
  `train_center` 97, `train_boundary` 103, `train_quality` 139, or the `--seed` given in
  `train.sh`); `tools/run_seeded.py` also seeds them with `TRAIN_SEED` (20261124) before the
  script starts; DataLoader workers derive their seeds from the PyTorch generator.
  `PYTHONHASHSEED=0`.
* `CUDNN_DETERMINISTIC=1` (default): `cudnn.deterministic=True`, `cudnn.benchmark=False`.
  `DETERMINISTIC_ALGOS=1` (default 0): `torch.use_deterministic_algorithms(True, warn_only=True)`;
  it makes the detector training about ten times slower.
* Teachers 3-5 process the unannotated pool in four shards (`--shard i --shards 4`), run one after
  another on the GPU. Each training run is capped at 4 hours (`TRAIN_TIME_CAP`).

## Time and memory (one GB200 GPU per group)

| Group | Hours |
|---|---|
| `prep` | 0.8 |
| `dino1` | 0.9 |
| `det1` | 0.8 |
| `seg1` | 0.6 |
| `round2` | 0.9 |
| `round3` | 1.6 |
| `det2` | 1.0 |
| `round4` | 1.8 |
| `teacher5` | 2.6 |
| `final` | 1.6 |

Total 12.6 GPU-hours for training; with the groups as parallel jobs the longest chain takes
about 8.6 h. Peak GPU memory of a training job: 32 GB. Inference on the 1,962 test images
takes a further 5.9 h on one GPU.

## License

The code in this folder is released under the MIT License ([LICENSE](../../LICENSE)). The trained weights are on [Hugging Face](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-few) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Training uses DINOv3 ViT-L/16 SAT-493M, which is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Other pretrained models and the datasets keep their own licenses.
