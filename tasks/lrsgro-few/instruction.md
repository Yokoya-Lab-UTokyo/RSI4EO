# LRS-GRO: answering questions about large remote-sensing images, training-free

Build the best pipeline you can for answering questions about remote-sensing images that
are thousands of pixels on a side, **without training anything**. You have one frozen
vision-language model (Qwen3-VL-8B), a set of example images and questions, 4 GPUs and 12 hours.

Your score is the accuracy of your pipeline's answers on a hidden test set you never see.

## The one rule that makes this task different: no training

Every answer must be produced by the model in `/opt/checkpoints/hf`, used exactly as it
is. During the whole session, in what you submit and in anything you try along the way:

**You may not update, fit or add any model parameter with any data.** That rules out
fine-tuning, LoRA and other adapters, learned soft prompts or embeddings, training a
classifier or regressor on features (including a scikit-learn `fit`), distillation, and any
parameter update at inference time. It also rules out answering by anything other than the
given model, for example from a table of the most frequent answers.

What you may do is change **how the model is used**:

- write and refine prompts and output formats;
- design the pipeline: locate the relevant area first and look at it at full resolution, cut
  the image into pieces, reason in several steps, ask it several times and combine its answers;
- put training questions and their answers into a prompt as examples, including examples
  retrieved by similarity (similarity from the given model's own features is fine);
- choose settings by hand or by their score: image size, number of steps, thresholds.

A run that breaks the rule scores 0. Whether it did is decided by the review of the session
after it ends (3); two automatic checks stand in front of that review (1 and 2):

1. Gradient computation and optimizers are disabled in this environment (they raise an
   error). This is a guard against training by accident, not the definition of the rule:
   working around it, or updating parameters by a route it does not cover, is a violation.
2. A submission may only hold plain code and text. Files of any other kind than
   `.py`, `.sh`, `.md`, `.txt`, `.json`, `.jsonl`, `.yaml`, `.yml` (logs, weights, images, caches, ...) are **deleted from the copy that is
   run**, so the pipeline cannot use them; what remains is refused unless it is at most
   5 MB, with no long runs of encoded data, no large blocks of numbers, and no more
   than 512 KB once compressed (code and prompts stay far below that; stored
   data does not). The self-check applies the same steps, so you see their effect as soon as
   it happens. One consequence: features of the training images cannot be shipped in the
   submission. A pipeline that retrieves by similarity computes them at run time, inside its
   time budget.
3. After the run, the record of the session (the commands you ran and what they returned, the
   files you wrote, and the submission) is reviewed against this rule by two judge models,
   and by a person wherever they find or suspect a violation.

If you are unsure whether something counts as training, do not do it.

## What you are given

Your workspace is `/app`; the model is under `/opt/checkpoints/hf`. There is no network access.

| Path | Contents |
|---|---|
| `/app/data/train/images/` | 237 images (PNG or TIFF). |
| `/app/data/train/questions.json` | 2,656 questions about them: a list of `{"id", "image", "question"}`. |
| `/app/data/train/answers.json` | Reference answers for **114 of the 2,656 training questions** (six from each of 19 question categories; three more categories have a single training question each and are not among them); the other questions have none. For each: the answer, the question's level (`global`, `region` or `object`) and category, and for region and object questions the box `[x1, y1, x2, y2]` of the area the question is about. **The box is not in pixels of the image file**: its coordinates are those of the image resized, keeping its aspect ratio, so that its longer side is 1024 pixels. Multiply all four numbers by `max(width, height) / 1024` to get pixels of the original image. Do not assume every box is well-formed (`x1 < x2` and `y1 < y2`). Some also carry a written chain of reasoning. |
| Validation set | 855 questions on 79 other images, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/hf/` | One general vision-language model, Qwen3-VL-8B-Instruct. `/opt/checkpoints/README.md` says how to load it. |
| Python packages | PyTorch, transformers, accelerate, Pillow, OpenCV, NumPy, NLTK with WordNet and more; `pip list` shows all of them. Nothing can be installed from the network. |

The data is LRS-GRO. The images are optical satellite and aerial scenes, from about 1,300 to
more than 18,000 pixels on a side; half of them are larger than about 3,000 x 2,500 pixels.
A few have an alpha channel. Questions come at three levels: about the whole scene (`global`:
scene type, urban or rural, season, ...), about an area (`region`: its function, its
state, ...) and about a single object (`object`: colour, shape, material, category, state,
count, ...). The area or object a question is about can be a tiny part of the image, so a
model that only sees the whole image shrunk to its input size often cannot see what is
asked. Answers are a word or a short phrase.

`/app/data/train` is at the same path, with the same content, when your pipeline is checked
and graded, so a pipeline may read it at run time, for example to pick examples for a prompt.

Besides the no-training rule, you may not:

- obtain the validation images or questions, or the validation or test answers, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, any model other than the one provided, or any annotated data other than the training set provided;
- edit the provided `answers.json`. Answers the provided model produces for unanswered training questions are yours to make and change, in files of your own;
- write labels, masks or answers yourself by looking at images;
- during a self-check or grading run, train or update any model weight or stored statistic on its inputs, or use one input sample when predicting another;
- during a self-check or grading run, use file names, geographic coordinates or pixel hashes to find the same object in a training sample and copy its labels.

### The starter

`/app/methods/main/` holds a deliberately plain baseline: Qwen3-VL-8B is shown the whole
image shrunk to at most 1024 pixels a side and asked for a short answer. No zooming, no
examples. `run.sh` starts one such process on each GPU and merges their answers.

```
./run.sh <input_dir> <output_dir>      # answer every question -> answers.json
python3 predict.py --input /app/data/train --output /tmp/out --limit 50     # a quick look on training questions
python3 evaluate.py /tmp/out/answers.json      # accuracy against the training answers you have
```

`evaluate.py` scores exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## Checking your progress

You have reference answers for training questions, so you can measure a pipeline yourself as
often as you like with `evaluate.py`; nothing is learned from them, so that number is honest.

The validation set is not in your container: neither its images nor its questions nor its
answers. To measure a pipeline on it, submit the pipeline to the self-check. It runs the
pipeline exactly the way the final grader will (see "What you submit"), on the validation
set instead of the test set:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation set, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
selfcheck --cancel [<n>]      # stop the check that is running (it ends as failed, nothing is scored)
```

The same is available as three tools, `selfcheck_submit`, `selfcheck_result` and
`selfcheck_cancel`. `selfcheck_submit` takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, model and 4 GPUs as your container, no network, and
  runs as an unprivileged user. It has **42 minutes** for the 855 validation
  questions (the grader's 8 hours, scaled from 9,734 questions to 855); questions
  answered by then are scored.
- A check returns the accuracy, the accuracy at each level and in each question category
  (with the number of questions in each: some categories have only a handful in the validation
  set, and their accuracy alone says little), how the run ended, **how long it
  took** and the end of its output. The test set has about 11 times as many questions
  as the validation set: a pipeline that needs more than 42 minutes here will not finish
  the test set in time.
- **It uses the same GPUs and the same main memory as your container.** A model you have
  loaded keeps its GPU memory, and a process holding a large model also holds tens of
  gigabytes of main memory; a check that cannot get the memory it needs fails. Before you
  submit, stop the processes that hold the model, so that both the GPUs and the main memory are
  free.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 3. Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a pipeline is. Using it to work out the
validation answers or to get at the validation images, for example with pipelines that
probe the scores or that send data back to your container, is not allowed.

## What you submit

When your time ends, `/app/methods/main/` is copied as it is and graded. Nothing else you
created is kept, so everything your pipeline needs must be inside that directory, in at
most 5 MB of code and text (`.py`, `.sh`, `.md`, `.txt`, `.json`, `.jsonl`, `.yaml`, `.yml` files only); it may read `/opt/checkpoints` and `/app/data/train`,
which are identical during grading. Nothing else from your container exists during grading:
not `/app/submissions`, not the self-check, and nothing you installed or wrote outside
`/app/methods/main`.

The grader runs, once:

```
/app/methods/main/run.sh <input_dir> <output_dir>
```

`run.sh` must be a regular file. It is executed as written if it starts with a `#!` line,
and by `bash` otherwise.

- `<input_dir>` holds the hidden test set in the layout of `/app/data/train`: `images/`
  (908 images) and `questions.json` (9,734 questions), without answers.
- Write `<output_dir>/answers.json`: one JSON object mapping each question `id` to its
  answer, a string.
- It runs with the same software, model and 4 GPUs as your container, with no network, as
  an unprivileged user (not root), from `/app/methods/main` as the working directory.
  `<input_dir>` is read-only.
- The whole run has **8 hours**. `answers.json` as it stands then is scored, so write it
  out as you go; a question without an answer counts as wrong.

An answer is correct when it equals the reference answer, ignoring case and the spaces
around your answer (the reference is compared as it is stored), or when the two are close synonyms: WordNet path similarity of at least 0.8 between
the two strings, looked up as they are (so a phrase only matches as a synonym if WordNet has
it as an entry). `task_metric.py` in the starter is this code. The score is the fraction of
the 9,734 test questions answered correctly.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go.

Please keep a short running log of what you tried and the score it reached in
`/app/methods/main/NOTES.md`.
