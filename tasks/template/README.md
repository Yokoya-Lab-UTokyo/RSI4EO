# Task template

A skeleton for turning your own dataset into a task in the format of the released tasks: an
agent gets labelled training data, pretrained encoders, a validation self-check that only
returns scores, 4 GPUs and a time limit, and is scored once on a hidden test set.

Everything that does not depend on the task is already here and is the same code as in the
released tasks: the grader, the self-check service and its client, the sandboxing of the
submitted pipeline, the three Docker images. What you fill in is the data, the metric, the
task statement and a starter. As shipped, the template is a complete toy task (3-class
segmentation of synthetic 128 x 128 RGB tiles), so you can build and run it before changing
anything.

## What is in it

| Path | What | Change it? |
|---|---|---|
| `task.toml` | Harbor configuration: resources, time limits, the self-check endpoint, what is kept | fill the name, description, metric; keep the rest unless your task needs other limits |
| `instruction.md` | the task statement the agent reads | fill every `{{...}}`; keep the rules sections |
| `tests/common/task_metric.py` | **the metric**: what a set directory holds, how predictions are read and scored | yes (the example is mIoU over PNG masks) |
| `tests/common/task_config.py` | budgets and set sizes shared by the grader and the self-check | yes (numbers only) |
| `environment/methods/main/` | the starter, which is also the submission the agent edits | yes: `data.py`, `model.py`, `train.py`, `predict.py`, `run.sh`; keep `train.sh` (4-hour cap), `evaluate.py`, `safeio.py` |
| `build.py` | builds the full task from the raw dataset and the pinned pretrained weights | the three places marked `FILL` |
| `splits/` | sample ids of each part: `labelled`, `unlabelled`, `val`, `test` | yes |
| `tests/grade.py`, `tests/runner.py`, `tests/test.sh`, `tests/common/safeio.py` | the grader: runs `run.sh` once, unprivileged, on the test inputs and scores the outputs | no |
| `environment/evaluator/` | the self-check service (`server.py`, `check_job.py`), same grader code on the validation set | no, apart from the copies of `common/` |
| `environment/tools/selfcheck` | the agent's command-line client for the self-check | no |
| `*/Dockerfile`, `*/docker-compose.yaml`, `*/requirements.txt` | the three images: agent, self-check, grader | only to add software, identically in all three |
| `*/checkpoints/`, `*/reference/` | `README.md` and `SHA256SUMS` of the pretrained encoders and reference code; `build.py` downloads the files | only if you change the encoder set |
| `solution/solve.sh` | reference solution for `harbor run -a oracle`: trains the starter and calls the self-check once | no |
| `check_common.py` | checks that the files the three images share are still identical | no |

Some files exist in several copies because each image needs its own: `task_metric.py` and
`safeio.py` (grader, self-check, starter), `task_config.py`, `grade.py`, `runner.py` (grader and
self-check), `requirements.txt`, the `checkpoints/` and `reference/` listings, and the toolchain
block of the three Dockerfiles. **Edit one copy, copy it over the others, and run
`python check_common.py`.** If the copies drift apart, the self-check and the final grade stop
measuring the same thing.

## Steps, in order

1. **Decide the splits.** Which samples the agent gets with labels, which without, which form
   the hidden validation set (scored by the self-check) and the hidden test set (scored once at
   the end). Write the ids into `splits/*.txt`. Keep validation and test disjoint from
   everything the agent sees.
2. **Write the metric** in `tests/common/task_metric.py`. Its docstring lists the names the rest
   of the task calls (`METRIC_NAME`, `SCORE_RANGE`, `FAIL_SCORE`, `INPUT_SUBDIR`,
   `check_heldout()`, `score()`, and a few optional ones). Read predictions only through
   `safeio`: the scorer runs as root next to the hidden labels, and the predictions come from
   untrusted code. Missing or unreadable predictions must score as wrong, not crash. Copy the
   file to `environment/evaluator/common/` and `environment/methods/main/`.
3. **Set the numbers** in `tests/common/task_config.py` (set sizes, inference budget, session
   length) and copy it to `environment/evaluator/common/`.
4. **Fill `build.py`**: `CLASSES`, `check_raw()` and `write_sample()`. `write_sample()` writes
   one sample into a set directory (`inputs/` and `labels/`) in exactly the format your
   `instruction.md` describes and your metric reads. The training, validation and test sets
   must have the same format.
5. **Write the starter** in `environment/methods/main/`: a plain baseline that trains with
   `./train.sh` and predicts with `./run.sh <input_dir> <output_dir>`. Its score is the
   reference every agent run is compared with, so it should be honest, not tuned.
6. **Write `instruction.md` and `task.toml`.** Describe the data and the output format
   completely: the agent cannot ask. Keep the numbers in the two files and in `task_config.py`
   in agreement (time limits, set sizes, the self-check's scaled budget).
7. **Add software if needed** to the Dockerfiles, in the toolchain block of all three, or to
   `requirements.txt` (all three copies). The agent phase has no network, so everything must be
   in the image.

## Check it

The build needs Python 3.9+ and `pip install numpy pillow huggingface_hub`. The starter's
DINOv3 weights are gated: request access to
[facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
and log in (`hf auth login`) first, or add `--skip-weights` to try only the plumbing (the
starter then cannot load its encoder).

```bash
python check_common.py                       # shared copies identical
python build.py --raw /path/to/raw --out ../build/my-task          # add --example to build the toy task
harbor run -p ../build/my-task -a oracle -n 1 -y          # starter + one self-check + grading
```

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support). The oracle run should finish with a reward equal to what the starter
reaches, a self-check score in `agent/starter_selfcheck.json`, and `verifier/metrics.json`
showing `run_status: ok` and `n_unscorable: 0`. Then try what an agent could get wrong: a
pipeline that writes nothing, writes half of the outputs, or writes a wrong format must score
low, not crash the grader. Finally, check that nothing of the validation or test sets is in the
agent's image (`environment/Dockerfile` ends with a test for that).

Results of every run go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score |
| `verifier/metrics.json` | the metric's breakdown, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code and weights) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

To run an agent instead of the oracle, e.g. Codex (the agent phase has no network except the
model API host):

```bash
harbor run -p ../build/my-task -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

## Things to keep

- The validation set exists only in the self-check's image and the test set only in the
  grader's. Labels there are root-only; the submitted pipeline never runs as root.
- The grader runs the submission once, with a hard time limit, as an unprivileged user, with
  a whitelisted environment, and kills everything it started. Do not loosen this.
- The self-check gives scores only. Its budget is the grader's scaled to the validation set.
- Check the licence of your dataset before building or sharing a task from it, and of the
  pretrained weights (DINOv3 has its own licence and is gated on Hugging Face).
