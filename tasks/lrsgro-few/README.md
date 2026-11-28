# LRS-GRO, training-free, 114 answered questions (`lrsgro-few`)

Visual question answering on remote-sensing images thousands of pixels a side
([LRS-GRO](https://huggingface.co/datasets/HappyBug/LRS-GRO)), **training-free**: the agent gets
one frozen vision-language model (Qwen3-VL-8B-Instruct), 237 images with 2,656 questions
(114 of them answered, six from each of 19 question categories), 12 hours on 4 GPUs, no network, and a
self-check service that scores its pipeline on 855 validation questions it never sees. It has
to build the best inference pipeline it can without updating any model parameter. The final
score is the answer accuracy on the 9,734 questions of the official test set. `instruction.md`
is exactly what the agent reads.

| | |
|---|---|
| Input | RGB images (`images/`) and `questions.json` |
| Output | `answers.json`, one answer per question |
| Answered training questions | 114 |
| Unanswered training questions | 2,542 |
| Validation (self-check only) / test | 855 / 9,734 questions on 79 / 908 images |
| Metric | answer accuracy |
| Agent time limit | 12 h, 4 GPUs, 32 CPUs, 512 GB RAM |

## Build

The data are not redistributed here. `build.py` downloads them from the official sources and
lays them out with the sample lists in `splits/`.

1. **LRS-GRO** is downloaded automatically from Hugging Face
   ([HappyBug/LRS-GRO](https://huggingface.co/datasets/HappyBug/LRS-GRO): `data/*.jsonl` and the
   14-part image archive, about 72 GB) with `--download`, or put it under `<raw>` yourself.
2. Build (Python 3.9+, `pip install huggingface_hub`):

   ```bash
   python3 build.py --raw <raw> --out ../build/lrsgro-few --download
   ```

   The validation set is a quarter of the images of the official training files (`sft` and
   `rl`, drawn separately); the test set is the official test file. Qwen3-VL-8B-Instruct is
   downloaded at a pinned revision into `../build/lrsgro-few/models/`. The data and the model are
   not copied into the images: the compose files bind them read-only from the host, and
   `build.py` writes their absolute paths into the compose files of the built task.
   `check_common.py` runs at the end.

Please check the terms of use of LRS-GRO before using the data.

## Run

The task is a [Harbor](https://github.com/harbor-framework/harbor) task (Harbor 0.24 or later,
Docker with GPU support).

```bash
# reference solution: runs the starter (the model answering directly) and calls the self-check once
harbor run -p ../build/lrsgro-few -a oracle -n 1 -y

# an agent, e.g. Codex; the agent phase has no network except the model API host
harbor run -p ../build/lrsgro-few -a codex -m <model> -n 1 -y \
  --allow-agent-host <model API host> --ak disable_web_search=true
```

Results go to `jobs/<start time>/<trial>/`:

| File | Content |
|---|---|
| `verifier/reward.json` | the score: test accuracy in [0, 1] |
| `verifier/metrics.json` | accuracy by question level and category, inference time, how the run ended |
| `artifacts/methods/main/` | the submitted pipeline (code only: no model parameter may change) |
| `artifacts/selfcheck/submissions.jsonl` | every self-check call with its time and scores |

The reference solution scores about 0.58.

## Layout

| Path | What |
|---|---|
| `instruction.md`, `task.toml` | task statement and Harbor configuration |
| `environment/` | agent image: `Dockerfile`, `requirements.txt`, the starter in `methods/main/`, the `selfcheck` client in `tools/` |
| `environment/evaluator/` | self-check service: runs a submitted pipeline on the validation questions with the grader's code |
| `tests/` | grader: runs `/app/methods/main/run.sh` once on the test questions and scores the answers |
| `solution/solve.sh` | reference solution |
| `splits/` | question ids of each part: `labelled.txt`, `unlabelled.txt`, `val.txt`, `test.txt` |
| `build.py`, `check_common.py` | build the full task; check the files the three images must share |
