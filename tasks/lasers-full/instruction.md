# LaSeRS reasoning segmentation of remote-sensing images

Build the best model you can for segmenting what a piece of text refers to in a
remote-sensing image, using **23,939 labelled queries**, pretrained encoders, general vision-language models, a
promptable segmentation model, 4 GPUs and 12 hours.

**What you submit must be a deep-learning model that you trained**: the masks have to be
predicted by neural networks, and at least part of the pipeline must have been trained or
fine-tuned by you on this data (fine-tuning a provided model counts; an ensemble is fine).
Classical or GIS processing may support it, for example as pre- and post-processing, but may
not replace it.

Your score is the gIoU of your model's masks on a hidden test set you never see.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/images/` | The training images (PNG or JPEG). |
| `/app/data/train/queries.json` | All 23,939 training queries on 15,251 images: a list of `{"id", "image", "query"}`. |
| `/app/data/train/labels/<id>_<k>.png` | The masks of every training query, one per target category in the order the query asks for them: `<id>_1.png` for the first category, `<id>_2.png` for the second, and so on. A mask is a single-channel 8-bit PNG of the image's size: 1 on every instance of that category the query refers to, 0 elsewhere. |
| `/app/data/train/annotations.json` | For the same queries: the target categories, in the order of the masks, with their bounding boxes `[x1, y1, x2, y2]` in pixels, a reference answer in words, whether the query is implicit, its form (question or phrase; the phrase form is spelled `phase` in the file, as in the source data) and the image's source. |
| Validation set | 1,600 queries on 1,600 other images, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Vision encoders (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0), three general vision-language models (Qwen3-VL-2B, 4B and 8B) and SAM 2.1 (Hiera Base+ and Large). Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories, for reference. See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, peft, accelerate, timm, segmentation-models-pytorch, pycocotools, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display. |

The data is LaSeRS. The images are optical aerial and satellite scenes, 600 to 1,024 pixels
on a side, at resolutions from 0.3 m to 30 m. A query is English
text that refers to something in its image, in one of several ways:

- **explicit** queries name what to segment ("the storage tanks next to the road");
  **implicit** ones describe it by its function or by reasoning ("where would a plane wait
  before take-off?"). Most queries are implicit;
- a query can refer to **one or several kinds of object** at once, and to every instance of
  each kind;
- the target can be a whole area, single objects, or a **part** of an object (the roof
  opening of a cooling tower, a wing);
- a query is written either as a **phrase** or as a **question**, and can be a few words or
  several sentences long.

There are 122 object categories. The answer to a query is an ordered list of masks: one mask
per target category the query asks for, in the order it asks for them, each covering every
instance of that category the query refers to. Some training images are stored more than once
under different file names, with different queries.

### The starter

`/app/methods/main/` holds a deliberately plain baseline that trains nothing, in two steps.
Qwen3-VL-8B, as it is, reads the image and the query and writes labelled bounding boxes of what
the query refers to; SAM 2.1 (Base+) turns each box into a mask, and the masks of boxes with the
same label are merged, in the order the labels first appear. `run.sh` runs one inference
process on each GPU.

```
./train.sh                      # trains nothing: scores the starter on 200 training queries
./run.sh <input_dir> <output_dir>      # write the ordered masks of every query
python3 predict.py --input /app/data/train --output /tmp/out --limit 50     # a quick look on training queries
python3 evaluate.py <pred_dir> [<label_dir>]     # gIoU and cIoU against masks you have
```

`evaluate.py` scores the masks exactly as the self-check does. It only looks at the queries
that have masks in `<pred_dir>`, whereas the self-check and the grader count every query
without a valid mask as entirely wrong.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: which models you use and how you combine them,
architecture, what is trained and how, loss, optimiser, schedule, augmentation, prompts,
pseudo-labelling and self-training on unlabelled queries and images, your own tools and
scripts, ensembling, test-time augmentation and post-processing. You may use any checkpoint
in `/opt/checkpoints` and any code in `/opt/reference`.

You may not:

- obtain the validation images or queries, or the validation or test masks, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the labels provided;
- edit the provided masks and annotations;
- write labels, masks or answers yourself by looking at images;
- during a self-check or grading run, train or update any model weight or stored statistic on its inputs, or use one input sample when predicting another;
- during a self-check or grading run, use file names, geographic coordinates or pixel hashes to find the same object in a training sample and copy its labels.

**No single training run may exceed 4 hours of wall-clock time.** Wrap your training commands
in `timeout 4h`.

## Checking your progress

The validation set is not in your container: neither its images nor its queries nor its
masks. To measure a model on it, submit your pipeline to the self-check. It runs the
pipeline exactly the way the final grader will (see "What you submit"), on the validation
set instead of the test set, and scores the masks:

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

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **5 hours 32 minutes** for the 1,600
  validation queries; masks written by then are scored. That is the grader's time per query (4 hours
  for 1,158 test queries): the validation set is the larger of the two, so a pipeline that needs its
  whole budget here just fits the grader's, and takes a large part of your session to check.
- A check returns the gIoU (`score`, the mean IoU over all true masks of the validation
  queries), the cIoU, the gIoU of each kind of query (explicit and implicit, one and several
  target categories, phrase and question), how the run ended, how long it took and the end of
  its output. A query with a missing or unreadable mask is scored as entirely wrong.
- **It uses the same GPUs as your container.** A model you have loaded keeps its GPU memory,
  and a check that cannot get the memory it needs fails; a check and a training run slow
  each other down.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 3. Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a model is. Using it to work out the
validation masks or to get at the validation images, for example with pipelines that probe
the scores or that send data back to your container, is not allowed.

## What you submit

When your time ends, `/app/methods/main/` is copied as it is and graded. Nothing else you
created is kept, so everything your pipeline needs, including trained weights, must be
inside that directory (it may read `/opt/checkpoints` and `/opt/reference`, which are identical
during grading). Nothing else from your container exists during grading: not `/app/data`,
not `/app/submissions`, not the self-check, and nothing you installed or wrote outside
`/app/methods/main`.

The grader runs, once:

```
/app/methods/main/run.sh <input_dir> <output_dir>
```

`run.sh` must be a regular file. It is executed as written if it starts with a `#!` line,
and by `bash` otherwise.

- `<input_dir>` holds the hidden test set in the layout of `/app/data/train`: `images/`
  (1,070 images) and `queries.json` (1,158 queries), nothing else.
- For every query, write its ordered masks `<output_dir>/<id>_1.png`, `<id>_2.png`, ...: one
  per target category, in the order the query asks for them, each a single-channel 8-bit PNG
  of the size of the query's image; every non-zero pixel is taken as part of the target. Masks
  are read from `_1` up to the first missing number.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Masks written by then are scored; any query without a
  valid mask counts as entirely wrong.

The score is the official LaSeRS gIoU. Every mask, yours and the true one, is resized to
1,024 x 1,024 pixels. Your k-th mask is compared with the query's k-th true mask; if you give
fewer masks than the query has, your last mask is repeated, and extra masks are ignored. The
intersection-over-union of each pair (1 if both are empty) is averaged over the true masks of
each of nine official subsets of the test queries (semantic-, instance- and part-level
targets; one and several categories; explicit and implicit; short and long queries; a query
can be in several), and the score is the mean of the nine. The self-check computes the same
per-mask IoU, averaged over all validation masks. The test queries are a balanced selection
across the kinds of query described above, so their mix differs somewhat from the training
queries (more implicit ones).

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
