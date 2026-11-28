# SEVIR precipitation nowcasting (`sevir-full`)

Nowcasting of weather-radar VIL ([SEVIR](https://registry.opendata.aws/sevir/)): from 13 frames
(65 minutes) forecast the next 12 (60 minutes), starting from **11,906 training events**. No
pretrained model is given. The agent has 12 hours on 4 GPUs, no network, and a self-check service
that scores its pipeline on 9,060 validation samples it never sees. The final score is the CSI-M
on 12,159 hidden test samples. `instruction.md` is exactly what the agent reads.

| | |
|---|---|
| Input | 13 frames of VIL, 384 x 384 px at 1 km, `uint8` `.npy` |
| Output | 12 forecast frames per sample, `.npy` of shape (12, 384, 384) |
| Training events | 11,906 (June 2017 to December 2018), 49 frames each |
| Validation (self-check only) / test | 9,060 / 12,159 samples (events of January-May 2019 / June-November 2019, 3 samples each) |
| Metric | CSI-M: the mean critical success index over the thresholds 16, 74, 133, 160, 181 and 219 |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

The split is Earthformer's: VIL events without missing data, training up to 2019-01-01,
validation up to 2019-06-01, test after.

## Build

The data are not redistributed here. With `--download`, `build.py` fetches the VIL files of SEVIR
from its public bucket (14 HDF5 files and `CATALOG.csv`, about 147 GB, no account needed) into
`<raw>`, or reads them from there (`CATALOG.csv`, `data/vil/<year>/*.h5`), and lays them out with
the event and sample lists in `splits/`. Build (Python 3.10+, `pip install numpy h5py`):

```bash
python3 build.py --raw <raw> --out ../build/sevir-full --download
python3 check_common.py ../build/sevir-full
```

The sets (about 165 GB) are too large to copy into images: they go to `../build/sevir-full/mounts/`, and the compose files bind them read-only into the
containers with the absolute path `build.py` wrote into them. Run `build.py` again if you move the
built task.
Please check the terms of use of SEVIR.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: runs the starter as shipped and calls the self-check once
harbor run -p ../build/sevir-full -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/sevir-full -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score, in [0, 1] |
| `verifier/metrics.json` | the score's breakdown, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.39.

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
