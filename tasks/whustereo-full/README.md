# WHU-Stereo disparity estimation (`whustereo-full`)

Disparity estimation for Gaofen-7 satellite stereo pairs
([WHU-Stereo](https://github.com/Sheng029/WHU-Stereo)), starting from **1,220 labelled pairs**, 233
pairs without ground truth and pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L,
ResNet-18/34/50/101, EfficientNet-B0). The agent has 12 hours on 4 GPUs, no network, and a
self-check service that scores its pipeline on 122 validation pairs it never sees. The final
score is 1 - D1 on 415 hidden test pairs. `instruction.md` is exactly what the agent reads.

| | |
|---|---|
| Input | left and right panchromatic images, 1024 x 1024 px, single-band 16-bit TIFF |
| Output | one single-band `float32` TIFF per pair: the disparity of every pixel of the left image |
| Labelled training pairs | 1,220 (the official training set) |
| Unlabelled pairs | 233 (the official pairs without ground truth, minus 14 that duplicate training pairs) |
| Validation (self-check only) / test | 122 / 415 (the official validation and test sets) |
| Metric | 1 - D1: the share of scored pixels whose disparity is within 3 px |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

## Build

The data are not redistributed here. `build.py` lays them out with the pair lists in `splits/`.

1. **WHU-Stereo**: download the dataset as described in the
   [WHU-Stereo README](https://github.com/Sheng029/WHU-Stereo) and unpack it into `<raw>` (the
   folder `experimental data` with `with ground truth/` and `without ground truth/`).
2. **DINOv3** (access request required). Request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
3. Build (Python 3.10+, `pip install numpy tifffile`):

   ```bash
   export HF_TOKEN=<your read token>
   python3 build.py --raw <raw> --out ../build/whustereo-full
   python3 check_common.py ../build/whustereo-full
   ```

   The other encoders and the reference code (DINOv3, DINOv2, and the StereoNet, PSMNet and
   HMSMNet code of the WHU-Stereo repository) are downloaded at pinned versions and checked
   against `SHA256SUMS`. Images and disparities are rewritten as plain TIFFs without georeferencing.

The starter's `environment/methods/main/model.py` is a PyTorch port of the StereoNet
implementation in the WHU-Stereo repository. Please check the terms of use of WHU-Stereo before
using the data.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: runs the starter as shipped and calls the self-check once
harbor run -p ../build/whustereo-full -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/whustereo-full -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score, in [0, 1] |
| `verifier/metrics.json` | the score's breakdown, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.74.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | task statement and Harbor configuration |
| `environment/` | agent image: `Dockerfile`, `requirements.txt`, the starter in `methods/main/`, the `selfcheck` client in `tools/` |
| `environment/evaluator/` | self-check service: runs a submitted pipeline on the validation set with the grader's code |
| `tests/` | grader: runs `/app/methods/main/run.sh` once on the test set and scores the output |
| `solution/solve.sh` | reference solution |
| `splits/` | which official item each id is: `labelled.txt`, `unlabelled.txt`, `val.txt`, `test.txt` |
| `build.py`, `check_common.py` | build the full task; check the files the three images must share |
