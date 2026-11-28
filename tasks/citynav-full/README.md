# CityNav language-goal aerial navigation (`citynav-full`)

Flying a drone to a place described in words over a city
([CityNav](https://github.com/water-cookie/citynav)), starting from **22,001 human-flown training
episodes** on 24 scenes, pretrained encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L,
ResNet-18/34/50/101, EfficientNet-B0), general vision-language models (Qwen3-VL 2B, 4B, 8B
Instruct) and a simulator. The agent has 12 hours on 4 GPUs, no network, and a self-check service
that scores its policy on 2,826 validation episodes on 4 scenes it never sees. The final score is
the success rate on 5,311 hidden test episodes on 6 other scenes. `instruction.md` is exactly what
the agent reads.

| | |
|---|---|
| Input | an episode (description, its phrases, start pose) and the scene's simulator: views, depth, cached detection maps |
| Output | the drone's moves, step by step, through the simulator |
| Training episodes | 22,001 (the official training set) |
| Validation (self-check only) / test | 2,826 / 5,311 (the official unseen validation and test sets) |
| Metric | success rate: the share of episodes ending within 20 m of the target |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

Episodes are those of the official evaluation (50 m above ground; flights whose final marker is
more than 30 m from the target, or whose teacher needs more than 500 moves, are left out).

## Build

The data are not redistributed here. `build.py` rasterises the scenes and lays everything out;
`splits/` lists which official episode each id is, and the build stops if they differ.

1. **CityNav**: clone [water-cookie/citynav](https://github.com/water-cookie/citynav) and unpack
   its data archive (`data.tar.gz`, linked from its README) into `<citynav>/data`.
2. **SensatUrban** (request form required): the point clouds of the 34 blocks CityNav uses, from
   [SensatUrban](https://github.com/QingyongHu/SensatUrban). Their licence does not allow
   redistribution.
3. **DINOv3** (access request required). Request access to
   [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
   on Hugging Face and create a read token.
4. Build (Python 3.10+, `pip install numpy opencv-python plyfile`; up to about 16 GB of memory per
   rasterising worker, `--workers`, default 2):

   ```bash
   export HF_TOKEN=<your read token>
   python3 build.py --citynav <citynav> --sensaturban <dir with *.ply> --out ../build/citynav-full
   python3 check_common.py ../build/citynav-full
   ```

   The encoders, Qwen3-VL and the DINOv3/DINOv2 reference code are downloaded at pinned versions
   and checked against `SHA256SUMS` and `hf_models.sha256`.

Qwen3-VL (29 GB) goes to `../build/citynav-full/mounts/`, and the compose files bind it read-only into the
containers with the absolute path `build.py` wrote into them. Run `build.py` again if you move the
built task.
The simulator in `environment/citynav/` is partly ported from the official CityNav code (MIT
licence, see `THIRD_PARTY_NOTICES.md`). Please check the terms of use of CityNav, CityRefer and
SensatUrban.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: runs the starter as shipped and calls the self-check once
harbor run -p ../build/citynav-full -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/citynav-full -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score, in [0, 1] |
| `verifier/metrics.json` | the score's breakdown, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution, which uses no model, scores about 0.23.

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
