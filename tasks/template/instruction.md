<!--
TEMPLATE. This is what the agent reads. Replace every {{...}} and every block marked FILL, then
delete these comments. The sections "What you may and may not do", "Checking your progress" and
"What you submit" are the rules shared by the paper's tasks: keep their wording, change only the
numbers and the description of the inputs and outputs. Numbers here must match task.toml and
common/task_config.py (validation and test sizes, the 4-hour inference budget, the self-check's
scaled budget, the session length).
-->
# {{Task title}}

{{One or two sentences: what to build, from how many labelled samples, with which resources and
how much time. Example: "Build the best semantic-segmentation model you can for land cover in
aerial tiles, using **N labelled tiles**, several pretrained encoders, 4 GPUs and 12 hours."}}

**What you submit must be a deep-learning model**: the {{outputs}} have to be predicted by a
neural network you trained (an ensemble of networks is fine). Classical or GIS processing
may support it, for example to make pseudo-labels or as pre- and post-processing, but may
not replace it.

Your score is the {{metric}} of your model's predictions on a hidden test set you never see.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/inputs/<id>.png` | {{The N training inputs.}} |
| `/app/data/train/labels/<id>.png` | {{One label per labelled training input.}} |
| `/app/data/unlabeled/inputs/` | {{FILL or delete: inputs given without labels.}} |
| Validation {{items}} | {{N_VAL}} of them, held by the self-check and not in your container, inputs included; see "Checking your progress". |
| `/app/data/classes.json` | {{Class ids and names (delete for tasks without classes).}} |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0), all pretrained on 3-channel RGB images. There is no pretrained decoder or task head. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories (model and training code), for reference. See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, timm, segmentation-models-pytorch, GDAL, rasterio, geopandas, shapely, pyproj, pyogrio, xarray, rioxarray, dask, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display: `qgis_process`, PyQGIS (`import qgis`), `saga_cmd`. `qgis_process plugins enable grassprovider` adds the GRASS algorithms. |

{{FILL: the data. What one input is (sensor, size, bands and their order, resolution, data
type, where the samples come from), what one label is (format, value range, the class table,
the label that is ignored when scoring). Give the agent everything it needs to read the files
without guessing.}}

### The starter

`/app/methods/main/` holds a deliberately plain baseline: {{one sentence on the starter, e.g.
"an EfficientNet-B0 encoder with an FPN decoder, trained with cross-entropy on the labelled
tiles"}}.

```
./train.sh                                   # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>            # write one prediction per input
python3 evaluate.py <pred_dir> <set_dir>     # the task's score against labels you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the data is used, self-supervised pretraining,
pseudo-labelling and self-training, classical or GIS processing, your own tools and scripts,
ensembling, test-time augmentation and post-processing. You may use any checkpoint in
`/opt/checkpoints` and any code in `/opt/reference`.

You may not:

- obtain the validation inputs, or the validation or test labels, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the labels provided;
- edit the provided label files.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The {{N_VAL}} validation {{items}} are not in your container: neither their inputs nor their labels.
To measure a model on them, submit your pipeline to the self-check. It runs the pipeline
exactly the way the final grader will (see "What you submit"), on the validation {{items}}
instead of the test {{items}}, and scores the predictions:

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
  network, and runs as an unprivileged user. It has **{{VAL_BUDGET, e.g. 3 hours 53 minutes}}** for the {{N_VAL}}
  {{items}} (the grader's 4 hours, scaled from {{N_TEST}} {{items}} to {{N_VAL}}); predictions written by then are scored.
- A check returns {{the score and its breakdown}}, how the run
  ended, how long it took and the end of its output. A missing or unreadable prediction is
  scored as entirely wrong.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 3. It uses the same GPUs as your container, so a check and a
  training run slow each other down.
- Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a model is. Using it to work out the
validation labels or to get at the validation inputs, for example with pipelines that
probe the scores or that send data back to your container, is not allowed.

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

- `<input_dir>` holds the hidden test set in the layout of `/app/data/train/inputs/`:
  {{N_TEST}} files {{`<id>.png`}}, {{from the same source as the training data}}.
- For every input `<input_dir>/{{<id>.png}}`, write `<output_dir>/{{<id>.png}}`: {{the exact
  output format: file type, size, data type, value range}}.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Predictions written by then are scored; any {{item}} without a
  valid prediction counts as entirely wrong.

{{FILL: the exact definition of the score, e.g. "The score is the mean, over the classes, of
intersection-over-union computed across all test pixels that are not ignored: the same
computation the self-check uses."}}

Your session can end at any moment once the {{12}} hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
