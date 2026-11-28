# bright-few: building-damage segmentation from 14 labelled pairs (BRIGHT)

A [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or newer). The agent gets 12 hours and 4 GPUs
to build a deep-learning model that maps, pixel by pixel, which buildings a disaster left
intact, damaged or destroyed. Each sample is a pair of a pre-event optical image and a
post-event SAR image on the same grid (BRIGHT, 14 disaster events, 1024 x 1024 pixels).

| | |
|---|---|
| Labelled training data | 14 pairs, one per event (BRIGHT's official few-shot list) |
| Unlabelled data | the other 2,904 pairs of BRIGHT's official training split (optical + SAR, no label) |
| Validation | the 450 pairs of BRIGHT's official validation split, held by a self-check service: the agent can run its pipeline on them and gets the scores, never the images or labels |
| Test | the 878 pairs of BRIGHT's official test split, used once by the grader |
| Metric | mean IoU over 4 classes (background, intact, damaged, destroyed; background is scored), in [0, 1] |
| Given to the agent | pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0, Swin-T, VMamba-T), the source code of DINOv3, DINOv2, BRIGHT, ChangeMamba and torchange, a two-encoder EfficientNet-B0 + FPN starter; no network |
| Resources | 4 GPUs, 32 CPUs, 512 GB memory; 12 h for the agent, 4 h of inference for grading |

`instruction.md` is the task as the agent reads it.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | the task text and the Harbor configuration |
| `environment/` | the agent's image (`Dockerfile`), the starter in `methods/main/`, the `selfcheck` command in `tools/`, and the self-check service in `evaluator/` |
| `tests/` | the grader: runs the submitted `/app/methods/main/run.sh` on the test pairs and scores the masks |
| `solution/solve.sh` | the reference run: trains the starter as shipped |
| `splits/` | the pair names of each part (`train.txt`, `unlabeled.txt`, `val.txt`, `test.txt`) and the class table |
| `build.py` | puts the data, the checkpoints and the reference code where the images expect them |
| `check_common.py` | checks that the files the agent side, the self-check and the grader share are identical |

The self-check and the grader use the same scoring code (`tests/common/seg_metric.py` and
its copies); `check_common.py` checks that the copies have not drifted.

## Build

1. **DINOv3 access.** The DINOv3 weights are gated: request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
2. **Data.** The BRIGHT archives (`pre-event.zip`, `post-event.zip`, `target.zip`, about
   13 GB) come from the Hugging Face dataset
   [Kullervo/BRIGHT](https://huggingface.co/datasets/Kullervo/BRIGHT). `build.py --download`
   fetches them at the pinned revision; or download them yourself into one directory.
3. Build, on Linux (about 35 GB of disk with the archives):

   ```bash
   HF_TOKEN=<your token> python3 build.py --raw /path/to/bright_archives --download
   ```

   It checks the archives, checkpoints and reference code against pinned hashes, copies each
   image out of the archives unchanged, and ends with `check_common.py --built`.

## Run

```bash
# reference solution: trains the starter as shipped and calls the self-check once
harbor run -p . -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p . -a codex -m <model> -n 1 -y   --allow-agent-host <model API host> --ak disable_web_search=true
```

The images need an NVIDIA GPU driver supporting CUDA 13.0 and a GPU of compute capability
8.0 or newer (the `selective_scan` kernels are built for sm_80, sm_90 and sm_100). The agent
phase has no network; the image build needs it.

The score is in `jobs/<job>/<trial>/verifier/reward.json`; `verifier/metrics.json` has the IoU
of each class and how the inference run ended.

For reference, the starter as shipped (`--agent oracle`, a single run) scored a test mIoU of
about 0.37.

## Licences

The task code is released under the repository's licence. The data are not included:
BRIGHT is distributed by its authors under CC BY 4.0 / CC BY-SA 4.0, with the optical images
under the terms of their providers (Maxar Open Data, NOAA, IGN); cite Chen et al., *BRIGHT*.
The checkpoints and reference code are downloaded from their own sources under their own
licences (DINOv3 License; Apache-2.0 for DINOv2, BRIGHT, ChangeMamba and torchange; BSD-3 for
torchvision; MIT for VMamba).
