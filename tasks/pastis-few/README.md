# PASTIS, 20 labelled series (`pastis-few`)

19-class crop-type semantic segmentation of Sentinel-2 image time series
([PASTIS](https://github.com/VSainteuf/pastis-benchmark)), starting from **20 labelled series**, a pool of 1,435 unlabelled series and
pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0). The agent has 12 hours on 4 GPUs, no network, and a self-check service that
scores its pipeline on 482 validation series it never sees. The final score is the mIoU over
the 19 classes on 496 hidden test series. `instruction.md` is exactly what the agent reads.

| | |
|---|---|
| Input | Sentinel-2 series, 10 bands, 128 x 128 px at 10 m (`S2_<id>.npy`) and their dates |
| Output | one single-channel 8-bit PNG per series, class ids 0-18 |
| Labelled training series | 20 |
| Unlabelled series | 1,435 |
| Validation (self-check only) / test | 482 / 496 (dataset folds 4 / 5; training from folds 1-3) |
| Metric | mIoU over 19 classes, computed over all test pixels |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

## Build

The data are not redistributed here. `build.py` downloads them from the official sources and
lays them out with the sample lists in `splits/`.

1. **PASTIS** is downloaded automatically from Hugging Face
   ([IGNF/PASTIS-HD](https://huggingface.co/datasets/IGNF/PASTIS-HD): the Sentinel-2 series,
   the annotations and `metadata.geojson`, about 39 GB) with `--download`, or put it under `<raw>` yourself.
2. **DINOv3** (access request required). Request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
3. Build (Python 3.9+, `pip install numpy pillow huggingface_hub`):

   ```bash
   export HF_TOKEN=<your read token>
   python3 build.py --raw <raw> --out ../build/pastis-few --download
   ```

   The other encoders and the DINOv3/DINOv2 reference code are downloaded automatically and
   checked against pinned hashes. The training labels given are those of the series in
   `splits/labelled.txt` (drawn so that every crop class appears in them).
   `check_common.py` runs at the end.

Please check the terms of use of PASTIS before using the data.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: trains the starter as shipped and calls the self-check once
harbor run -p ../build/pastis-few -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/pastis-few -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score: test mIoU in [0, 1] |
| `verifier/metrics.json` | per-class IoU, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.14 test mIoU.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | task statement and Harbor configuration |
| `environment/` | agent image: `Dockerfile`, `requirements.txt`, the starter in `methods/main/`, the `selfcheck` client in `tools/` |
| `environment/evaluator/` | self-check service: runs a submitted pipeline on the validation series with the grader's code |
| `tests/` | grader: runs `/app/methods/main/run.sh` once on the test series and scores the masks |
| `solution/solve.sh` | reference solution |
| `splits/` | series ids of each part: `labelled.txt`, `unlabelled.txt`, `val.txt`, `test.txt` |
| `build.py`, `check_common.py` | build the full task; check the files the three images must share |
