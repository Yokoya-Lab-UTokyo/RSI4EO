# LaSeRS reasoning segmentation (`lasers-full`)

Segmenting what a piece of text refers to in a remote-sensing image
([LaSeRS](https://huggingface.co/datasets/earth-insights/LaSeRS)), starting from **23,939 labelled
queries**, pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101,
EfficientNet-B0), general vision-language models (Qwen3-VL 2B, 4B, 8B Instruct) and SAM 2.1. The
agent has 12 hours on 4 GPUs, no network, and a self-check service that scores its pipeline on
1,600 validation queries it never sees. The final score is the official LaSeRS gIoU on the 1,158
test queries. `instruction.md` is exactly what the agent reads.

| | |
|---|---|
| Input | an image and a query (`queries.json`) |
| Output | one single-channel 8-bit PNG mask per target category of the query, in order |
| Labelled training queries | 23,939 |
| Unlabelled queries | 0 |
| Validation (self-check only) / test | 1,600 (whole scenes cut from the official training set) / 1,158 (the official test set) |
| Metric | gIoU, the mean over the nine official test subsets |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

## Build

The data are not redistributed here. `build.py` lays them out with the query lists in `splits/`
(each id with its official annotation file and entry).

1. **LaSeRS** is downloaded from Hugging Face (`train.tar.gz`, `test.tar.gz`, 12.5 GB) and unpacked
   into `<raw>` with `--download`, or unpack them there yourself.
2. **DINOv3** (access request required). Request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
3. Build (Python 3.10+, `pip install numpy pillow pycocotools`):

   ```bash
   export HF_TOKEN=<your read token>
   python3 build.py --raw <raw> --out ../build/lasers-full --download
   python3 check_common.py ../build/lasers-full
   ```

   The encoders, Qwen3-VL, SAM 2.1 and the DINOv3/DINOv2 reference code are downloaded at pinned
   versions and checked against `SHA256SUMS` and `hf_models.sha256`. Images are the official
   files; masks are written from the official annotations.

Qwen3-VL and SAM 2.1 (31 GB) go to `../build/lasers-full/mounts/`, and the compose files bind them read-only into the
containers with the absolute path `build.py` wrote into them. Run `build.py` again if you move the
built task.
Please check the terms of use of LaSeRS and of the models.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: runs the starter as shipped and calls the self-check once
harbor run -p ../build/lasers-full -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/lasers-full -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score, in [0, 1] |
| `verifier/metrics.json` | the score's breakdown, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.56.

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
