# SEVIR precipitation nowcasting from weather-radar sequences

Build the best nowcasting model you can for weather radar: from the last 65 minutes of radar
images, forecast the next 60 minutes. You have **11,906 training events**, 4 GPUs and 12 hours.

**What you submit must be a deep-learning model**: the forecasts have to be produced by a
neural network you trained (an ensemble of networks is fine). Classical processing may support
it, for example as pre- and post-processing, but may not replace it.

Your score is the CSI-M of your model's forecasts on a hidden test set you never see.

## What you are given

Your workspace is `/app`. There is no network access, and no pretrained model is provided
for this task.

| Path | Contents |
|---|---|
| `/app/data/train/events/<event>.npy` | The 11,906 training events, one file each. |
| `/app/data/train/events.csv` | For every event, in time order: its start time (UTC, of the first frame), whether it is a storm or a random event, and the latitude and longitude of the centre of its area. |
| Validation samples | 9,060 of them, held by the self-check and not in your container, inputs included; see "Checking your progress". |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| Python packages | PyTorch, torchvision, timm, segmentation-models-pytorch, einops, xarray, dask, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display. |

The data is the VIL (vertically integrated liquid) product of SEVIR: mosaics of the NEXRAD
weather radars over the continental United States. An event is one 384 km x 384 km area seen
for 4 hours: 49 frames 5 minutes apart, 384 x 384 pixels at 1 km per pixel, stored as a NumPy
array of shape `(49, 384, 384)`, `uint8`. A value is SEVIR's quantised VIL level, from 0 (no
echo) to 255; higher means heavier precipitation. Storm events are centred on reported severe
weather; random events are drawn at random times and places, weighted towards areas with
echoes.

A **sample** is 25 consecutive frames of one event: 13 input frames, then the 12 frames to
forecast (5 to 60 minutes ahead). The training events are from June 2017 to December 2018. The
validation samples are from events of January to May 2019, the test samples from events of June
to November 2019, so validation is mostly winter and spring weather and test mostly summer and
autumn weather. Each validation or test event gives 3 samples, frames 0-24, 12-36 and 24-48.
Validation and test samples carry only their 13 input frames: no time, place or event, and
their ids are random.

To look at a frame, write it to a PNG first (for example with Matplotlib).

### The starter

`/app/methods/main/` holds a deliberately plain baseline: a 2-D U-Net that takes the 13 input
frames as channels and outputs the 12 future frames, trained with mean squared error on random
25-frame windows of the training events, on one GPU. It models nothing about motion.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one forecast per input sequence
python3 make_holdout.py --last 300 --out /app/holdout     # samples cut from the last 300 training events
python3 evaluate.py <pred_dir> <set_dir>     # CSI-M and its breakdown against targets you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the frames and the event times and places are used, self-supervised
pretraining, your own tools and scripts, ensembling and post-processing.

You may not:

- obtain the validation inputs, or the validation or test targets, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any data other than the data provided;
- write labels, masks or answers yourself by looking at images;
- during a self-check or grading run, train or update any model weight or stored statistic on its inputs, or use one input sample when predicting another;
- during a self-check or grading run, use file names, geographic coordinates or pixel hashes to find the same object in a training sample and copy its labels.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 9,060 validation samples are not in your container: neither their inputs nor their
targets. To measure a model on them, submit your pipeline to the self-check. It runs the
pipeline exactly the way the final grader will (see "What you submit"), on the validation
samples instead of the test samples, and scores the forecasts:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation samples, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
selfcheck --cancel [<n>]      # stop the check that is running (it ends as failed, nothing is scored)
```

The same is available as three tools, `selfcheck_submit`, `selfcheck_result` and
`selfcheck_cancel`. `selfcheck_submit` takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software and 4 GPUs as your container, no network, and runs as
  an unprivileged user. It has **2 hours 58 minutes** for the 9,060 samples (the grader's 4
  hours, scaled from 12,159 samples to 9,060); forecasts written by then are scored.
- A check returns the CSI-M, the CSI at each threshold, the CSI-M at each lead time, the CSI-M
  after 4 x 4 and 16 x 16 max-pooling, the HSS and the mean squared error, how the run ended,
  how long it took and the end of its output. A missing or unreadable forecast is scored as a
  forecast of 0 everywhere.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 3. It uses the same GPUs as your container, so a check and a
  training run slow each other down.
- Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a model is. Using it to work out the
validation targets or to get at the validation inputs, for example with pipelines that
probe the scores or that send data back to your container, is not allowed.

## What you submit

When your time ends, `/app/methods/main/` is copied as it is and graded. Nothing else you
created is kept, so everything your pipeline needs, including trained weights, must be
inside that directory. Nothing else from your container exists during grading: not
`/app/data`, not `/app/submissions`, not the self-check, and nothing you installed or wrote
outside `/app/methods/main`.

The grader runs, once:

```
/app/methods/main/run.sh <input_dir> <output_dir>
```

`run.sh` must be a regular file. It is executed as written if it starts with a `#!` line,
and by `bash` otherwise.

- `<input_dir>` holds the hidden test set: 12,159 files `<id>.npy`, each the 13 input frames
  of one sample, `uint8`, shape `(13, 384, 384)`, and nothing else.
- For every `<input_dir>/<id>.npy`, write `<output_dir>/<id>.npy`: the 12 forecast frames as a
  NumPy array of shape `(12, 384, 384)`, `uint8`, `float16` or `float32`, in VIL levels 0-255
  (values outside are clipped). `uint8` forecasts of the test set take about 21 GB.
- It runs with the same software and 4 GPUs as your container, with no network, as an
  unprivileged user (not root), from `/app/methods/main` as the working directory.
  `<input_dir>` is read-only.
- The whole run has **4 hours**. Forecasts written by then are scored; a sample without a
  valid forecast is scored as a forecast of 0 everywhere.

The score is CSI-M. For each threshold 16, 74, 133, 160, 181 and 219, a pixel of a frame is a
hit when both the forecast and the truth are at or above the threshold, a miss when only the
truth is, and a false alarm when only the forecast is. Hits, misses and false alarms are added
up over all pixels, all 12 lead times and all test samples, and the critical success index
CSI = hits / (hits + misses + false alarms) is computed for each threshold. CSI-M is the mean
of the six. It is the same computation the self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
