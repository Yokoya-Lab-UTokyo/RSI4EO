# hrsid-few: SAR ship instance segmentation from 36 annotated images (HRSID)

A [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or newer). The agent
gets 12 hours and 4 GPUs to build a deep-learning model that finds ships in SAR images and
outlines each one with an instance mask. The images are HRSID's 800 x 800 JPG chips
(Sentinel-1B, TerraSAR-X and TanDEM-X; ports, coasts and open sea).

| | |
|---|---|
| Annotated training data | 36 images (109 ships), one per scene, from the training pool |
| Unlabelled data | the other 3,054 images of the training pool |
| Training pool | HRSID's official training split without the validation scenes: 3,090 images from 117 scenes |
| Validation | 552 images: 20 whole scenes of the official training split, held by a self-check service; the agent can run its pipeline on them and gets the scores, never the images or annotations |
| Test | HRSID's official test split, 1,962 images, used once by the grader |
| Metric | COCO mask AP (IoU 0.50 to 0.95) of the ship instances, in [0, 1] |
| Given to the agent | pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0), MMDetection 3.3.0, MMCV 2.2.0 and Detectron2 installed, the source code of DINOv3, DINOv2, Detectron2 and MMDetection, a Mask R-CNN starter with an EfficientNet-B0 + FPN backbone; no pretrained detector and no network |
| Resources | 4 GPUs, 32 CPUs, 512 GB memory; 12 h for the agent, 4 h of inference for grading |

`instruction.md` is the task as the agent reads it.

Validation and test images carry random names in the package: an official file name gives the
scene and the pixel window, and the official test split shares scenes (and overlapping
windows) with the training split. `splits/val.txt` and `splits/test.txt` list
`<official name> <name in the package>`; `splits/` is not part of any image.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | the task text and the Harbor configuration |
| `environment/` | the agent's image (`Dockerfile`, the detection stack pins in `requirements-det.txt`), the starter in `methods/main/`, the `selfcheck` command in `tools/`, and the self-check service in `evaluator/` |
| `tests/` | the grader: runs the submitted `/app/methods/main/run.sh` on the test images and scores the predictions |
| `solution/solve.sh` | the reference run: trains the starter as shipped |
| `splits/` | the image names of each part (`train.txt`, `unlabeled.txt`, `val.txt`, `test.txt`) |
| `build.py` | puts the data, the detection wheels, the checkpoints and the reference code where the images expect them |
| `check_common.py` | checks that the files the agent side, the self-check and the grader share are identical |

The self-check and the grader use the same scoring code (`tests/common/ship_metric.py` and
its copies); `check_common.py` checks that the copies have not drifted.

## Build

1. **DINOv3 access.** The DINOv3 weights are gated: request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
2. **Data.** Download `HRSID_jpg.zip` (614 MB, the JPG release) from the Google Drive link in
   [chaozhong2010/HRSID](https://github.com/chaozhong2010/HRSID) into one directory.
   `build.py --download` tries to fetch it, but Google Drive may refuse scripted downloads.
3. Build, on Linux (about 5 GB of disk with the archive and the checkpoints):

   ```bash
   HF_TOKEN=<your token> python3 build.py --raw /path/to/hrsid
   ```

   It checks the archive, the MMCV and Detectron2 wheels (prebuilt for CUDA 13 and
   PyTorch 2.14 by [Astral](https://wheels.astral.sh); both x86-64 and ARM64 builds are
   fetched, the Dockerfile installs the one for the build machine), the checkpoints and the
   reference code against pinned hashes, copies each image out of the archive unchanged, and
   ends with `check_common.py --built`.

## Run

```bash
# reference solution: trains the starter as shipped and calls the self-check once
harbor run -p . -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p . -a codex -m <model> -n 1 -y   --allow-agent-host <model API host> --ak disable_web_search=true
```

The images need an NVIDIA GPU driver supporting CUDA 13.0. The agent phase has no network;
the image build needs it.

The score is in `jobs/<job>/<trial>/verifier/reward.json`; `verifier/metrics.json` has mask
AP at IoU 0.50 and 0.75, AP by ship size and how the inference run ended.

For reference, the starter as shipped (`--agent oracle`, a single run) scored a test mask AP
of about 0.37.

## Licences

The task code is released under the repository's licence. The data are not included: HRSID
is distributed by its authors through [github.com/chaozhong2010/HRSID](https://github.com/chaozhong2010/HRSID);
cite Wei et al., *HRSID: A High-Resolution SAR Images Dataset for Ship Detection and Instance
Segmentation*, IEEE Access 2020. The checkpoints, wheels and reference code are downloaded
from their own sources under their own licences (DINOv3 License; Apache-2.0 for DINOv2,
Detectron2, MMDetection and MMCV; BSD-3 for torchvision).
