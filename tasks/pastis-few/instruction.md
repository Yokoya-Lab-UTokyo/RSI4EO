# PASTIS crop-type segmentation from 20 labelled time series

Build the best semantic-segmentation model you can for crop types in Sentinel-2 image time
series, starting from only **20 labelled series**. You also have 1,435 unlabelled series from the same regions, several pretrained encoders, 4 GPUs and 12 hours.

**What you submit must be a deep-learning model**: the masks have to be predicted by a
neural network you trained (an ensemble of networks is fine). Classical or GIS processing
may support it, for example to make pseudo-labels or as pre- and post-processing, but may
not replace it.

Your score is the mean IoU of your model's predictions on a hidden test set you never see.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/inputs/S2_<id>.npy` | All 1,455 training series. Only 20 of them have a label; the rest are unlabelled. |
| `/app/data/train/inputs/metadata.json` | For every series: its Sentinel-2 tile and the acquisition date of each of its images. |
| `/app/data/train/labels/<id>.png` | The 20 labels: 5 series from each of the 4 Sentinel-2 tiles. Together they contain all 19 classes. |
| Validation series | 482 of them, held by the self-check and not in your container, inputs included; see "Checking your progress". |
| `/app/data/classes.json` | Class ids and names. |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0), all pretrained on 3-channel RGB images. There is no pretrained decoder or segmentation head. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories (model and training code), for reference. See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, timm, segmentation-models-pytorch, GDAL, rasterio, geopandas, shapely, pyproj, pyogrio, xarray, rioxarray, dask, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display: `qgis_process`, PyQGIS (`import qgis`), `saga_cmd`. `qgis_process plugins enable grassprovider` adds the GRASS algorithms. |

Each series is one 1.28 km x 1.28 km patch in France observed by Sentinel-2 over one
growing season, from September 2018 to October 2019: a NumPy array of shape `(T, 10, 128, 128)`, `int16`, at 10 m per pixel. `T`, the
number of images, differs between series (38 to 61). The 10 channels are the bands B2, B3,
B4, B5, B6, B7, B8, B8A, B11 and B12, in that order; the 20 m bands are resampled to 10 m.
Images are not filtered for clouds. `metadata.json` maps each `<id>` to
`{"tile": ..., "dates": [yyyymmdd, ...]}`, one date per image in the order of the array.
The series come from four Sentinel-2 tiles.

Labels are single-channel 8-bit PNGs of 128 x 128 pixels, one class id per pixel:

| id | class | id | class | id | class |
|---|---|---|---|---|---|
| 0 | background | 7 | sunflower | 14 | leguminous fodder |
| 1 | meadow | 8 | grapevine | 15 | soybeans |
| 2 | soft winter wheat | 9 | beet | 16 | orchard |
| 3 | corn | 10 | winter triticale | 17 | mixed cereal |
| 4 | winter barley | 11 | winter durum wheat | 18 | sorghum |
| 5 | winter rapeseed | 12 | fruits, vegetables, flowers | 19 | void |
| 6 | spring barley | 13 | potatoes | | |

`19` (void) marks pixels without a usable label, mostly parcels cut by the patch border. It is
ignored when scoring, and is never a correct prediction. `0` (background, everything that is
not a labelled parcel) is a class like the others and is scored.

### The starter

`/app/methods/main/` holds a deliberately plain baseline: an EfficientNet-B0 encoder applied
to every image of a series, the features averaged over time, an FPN decoder, trained with cross-entropy on the 20 labelled series.
It models nothing about time.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one mask per series
python3 evaluate.py <pred_dir> <set_dir>     # mIoU and per-class IoU against labels you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the data and the dates are used, self-supervised pretraining,
pseudo-labelling and self-training, classical or GIS processing, your own tools and scripts,
ensembling, test-time augmentation and post-processing. You may use any checkpoint in
`/opt/checkpoints` and any code in `/opt/reference`.

You may not:

- obtain the validation inputs, or the validation or test labels, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the 20 labels provided;
- edit the 20 provided label files. Labels you create for other series, by any means, are yours to make and change.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 482 validation series are not in your container: neither their inputs nor their labels.
To measure a model on them, submit your pipeline to the self-check. It runs the pipeline
exactly the way the final grader will (see "What you submit"), on the validation series
instead of the test series, and scores the masks:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation series, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
selfcheck --cancel [<n>]      # stop the check that is running (it ends as failed, nothing is scored)
```

The same is available as three tools, `selfcheck_submit`, `selfcheck_result` and
`selfcheck_cancel`. `selfcheck_submit` takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **3 hours 53 minutes** for the 482
  series (the grader's 4 hours, scaled from 496 series to 482); masks written by then are scored.
- A check returns the mean IoU over the 19 classes, the IoU of each class, how the run
  ended, how long it took and the end of its output. A missing or unreadable mask is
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
  496 files `S2_<id>.npy` and a `metadata.json`, from the same four Sentinel-2 tiles and the same period.
- For every series `<input_dir>/S2_<id>.npy`, write `<output_dir>/<id>.png`: a
  single-channel 8-bit PNG of 128 x 128 pixels, each pixel a class id 0-18.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Masks written by then are scored; any series without a
  valid mask counts as entirely wrong.

The score is the mean, over the 19 classes (0-18), of intersection-over-union computed across
all test pixels that are not void: the same computation the self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
