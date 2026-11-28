# Open-Canopy, 1,000 labelled tiles (`ocanopy-few`)

Canopy height regression from very-high-resolution SPOT 6-7 images
([Open-Canopy](https://huggingface.co/datasets/AI4Forest/Open-Canopy)), starting from **1,000 labelled tiles**, a pool of 65,339 unlabelled tiles and
pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0). The agent has 12 hours on 4 GPUs, no network, and a self-check service that
scores its pipeline on 7,369 validation tiles it never sees. The final score is 1 - MAE / 8 m
on 13,675 hidden test tiles. `instruction.md` is exactly what the agent reads.

| | |
|---|---|
| Input | 4-band (RGB + near infrared) 8-bit GeoTIFF, 667 x 667 px at 1.5 m (1 km tiles) |
| Output | one single-channel 16-bit PNG per tile, height in decimetres |
| Labelled training tiles | 1,000 |
| Unlabelled tiles | 65,339 |
| Validation (self-check only) / test | 7,369 / 13,675 (the official val / test splits) |
| Metric | 1 - MAE / 8 (MAE in metres over the scored vegetation pixels; not below 0) |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

## Build

The data are not redistributed here. `build.py` downloads them from the official sources and
lays them out with the sample lists in `splits/`.

1. **Open-Canopy** is downloaded automatically from Hugging Face
   ([AI4Forest/Open-Canopy](https://huggingface.co/datasets/AI4Forest/Open-Canopy): the
   `canopy_height/` part without `predictions/`, about 360 GB) with `--download`, or put it under `<raw>` yourself.
2. **DINOv3** (access request required). Request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
3. Build (Python 3.9+, `pip install numpy pillow rasterio geopandas pyarrow shapely huggingface_hub`):

   ```bash
   export HF_TOKEN=<your read token>
   python3 build.py --raw <raw>/canopy_height --out ../build/ocanopy-few --download --workers 16
   ```

   Every tile of `splits/` is cut from the yearly mosaics as a 667 x 667 window; tile ids are
   hashes, so that file names carry no position. The other encoders and the DINOv3/DINOv2
   reference code are downloaded automatically and checked against pinned hashes. The training labels given are those of the 1,000 tiles in `splits/labelled.txt`, spread over the training area.
   `check_common.py` runs at the end.

Please check the terms of use of Open-Canopy before using the data.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: trains the starter as shipped and calls the self-check once
harbor run -p ../build/ocanopy-few -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/ocanopy-few -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score: 1 - MAE / 8 on the test tiles, in [0, 1] |
| `verifier/metrics.json` | MAE and other error measures, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.49.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | task statement and Harbor configuration |
| `environment/` | agent image: `Dockerfile`, `requirements.txt`, the starter in `methods/main/`, the `selfcheck` client in `tools/` |
| `environment/evaluator/` | self-check service: runs a submitted pipeline on the validation tiles with the grader's code |
| `tests/` | grader: runs `/app/methods/main/run.sh` once on the test tiles and scores the height maps |
| `solution/solve.sh` | reference solution |
| `splits/` | tile ids of each part: `labelled.txt`, `unlabelled.txt`, `val.txt`, `test.txt` |
| `build.py`, `check_common.py` | build the full task; check the files the three images must share |
