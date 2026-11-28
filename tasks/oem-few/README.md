# OpenEarthMap, six labelled tiles (`oem-few`)

8-class land-cover segmentation of sub-metre RGB imagery ([OpenEarthMap](https://open-earth-map.org/)),
starting from **six labelled tiles** (one per continent), a pool of 4,194 unlabelled tiles and
pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101,
EfficientNet-B0). The agent has 12 hours on 4 GPUs, no network, and a self-check service that
scores its pipeline on 300 validation tiles it never sees. The final score is the mIoU over
the 8 classes on 500 hidden test tiles. `instruction.md` is exactly what the agent reads.

| | |
|---|---|
| Input | 8-bit RGB GeoTIFF, about 0.2-0.5 m per pixel |
| Output | one single-channel PNG per tile, class ids 1-8 |
| Labelled training tiles | 6 |
| Unlabelled tiles | 4,194 |
| Validation (self-check only) / test | 300 / 500 |
| Metric | mIoU over 8 classes, computed over all test pixels |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

## Build

The data are not redistributed here. `build.py` downloads them from the official sources and
lays them out with the sample lists in `splits/`.

1. **xBD** (registration required). 1,162 of the OpenEarthMap tiles used here take their RGB from the
   pre-disaster images of [xBD](https://xview2.org/dataset). Register there, download the
   challenge release (`train`, `tier3`, `test`, `hold`) and extract it so that
   `<raw>/xbd/{train,tier3,test,hold}/images/*_pre_disaster.png` exist.
2. **DINOv3** (access request required). Request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
3. Build (Python 3.9+, `pip install numpy pillow rasterio`):

   ```bash
   export HF_TOKEN=<your read token>
   python3 build.py --raw <raw> --out ../build/oem-few
   ```

   OpenEarthMap (Zenodo record 7223446, 9.1 GB), the other encoders and the DINOv3/DINOv2
   reference code are downloaded automatically and checked against pinned hashes. The result
   is about 20 GB. `check_common.py` runs at the end and confirms that the agent image, the
   self-check service and the grader use the same scoring code, packages and checkpoints.

Please check the terms of use of OpenEarthMap and xBD before using the data.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: trains the starter as shipped and calls the self-check once
harbor run -p ../build/oem-few -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/oem-few -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score: test mIoU in [0, 1] |
| `verifier/metrics.json` | per-class IoU, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.34 test mIoU.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | task statement and Harbor configuration |
| `environment/` | agent image: `Dockerfile`, `requirements.txt`, the starter in `methods/main/`, the `selfcheck` client in `tools/` |
| `environment/evaluator/` | self-check service: runs a submitted pipeline on the validation tiles with the grader's code |
| `tests/` | grader: runs `/app/methods/main/run.sh` once on the test tiles and scores the masks |
| `solution/solve.sh` | reference solution |
| `splits/` | tile names of each part, and the xBD file of each tile whose RGB comes from xBD |
| `build.py`, `check_common.py` | build the full task; check the files the three images must share |
