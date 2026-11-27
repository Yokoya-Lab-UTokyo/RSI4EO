# Open-Canopy canopy height from 1,000 labelled tiles

Build the best model you can for estimating canopy height from very-high-resolution
satellite images, starting from only **1,000 labelled tiles**. You also have 65,339 unlabelled tiles, several pretrained encoders, 4 GPUs and 12 hours.

**What you submit must be a deep-learning model**: the height maps have to be predicted by
a neural network you trained (an ensemble of networks is fine). Classical or GIS processing
may support it, for example to make pseudo-labels or as pre- and post-processing, but may
not replace it.

Your model is judged by the mean absolute error (MAE) of its heights, in metres, on a hidden
test set you never see. The score is **1 - MAE / 8** (MAE in metres; never below 0), so higher is
better: 8 m is roughly the error of predicting one constant height everywhere, an MAE of 4 m scores 0.5
and an MAE of 3 m scores 0.625. A run that produces nothing scores 0.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/images/<id>.tif` | All 66,339 training tiles. Only 1,000 of them have a height map; the rest are unlabelled. |
| `/app/data/train/heights/<id>.png` | True canopy height maps. The 1,000 labelled tiles, chosen to be spread over the whole area. |
| `/app/data/train/masks/<id>.png` | For each height map, the pixels that count when a prediction is scored. |
| Validation tiles | 7,369 of them, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0), all pretrained on 3-channel RGB images. There is no pretrained decoder or regression head. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories (model and training code), for reference. See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, timm, segmentation-models-pytorch, GDAL, rasterio, geopandas, shapely, pyproj, pyogrio, xarray, rioxarray, dask, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display: `qgis_process`, PyQGIS (`import qgis`), `saga_cmd`. `qgis_process plugins enable grassprovider` adds the GRASS algorithms. |

The data is Open-Canopy with its official training, validation and test split. Each tile is 1 km x 1 km somewhere in France:

- **Image**: a SPOT 6-7 satellite image, pansharpened to 1.5 m per pixel, as a
  TIFF of 667 x 667 pixels with 4 bands, `uint8`: red, green, blue, near infrared. The
  images are from 2021, 2022 and 2023.
- **Height map**: the height of the canopy above the ground measured by airborne laser
  scanning in the same year, on the same 1.5 m grid, as a single-channel 16-bit PNG of
  667 x 667 pixels. Values are in **decimetres** (divide by 10 for metres). Ground and
  water are 0. The laser survey and the satellite image are not from the same day, so the
  two can disagree where trees were cut or grew in between.
- **Mask**: a single-channel 8-bit PNG, 1 where a pixel is scored and 0 elsewhere. Scored
  pixels are vegetation (high vegetation in the laser survey, or inside a mapped forest
  plot) whose true height is below 60 m; they are about half of all pixels. Buildings,
  fields, roads and water are outside the mask: what you predict there does not matter.

Tile ids are arbitrary: they say nothing about where or when a tile was taken, and the
images carry no georeferencing. Training, validation and test tiles are different places; the test tiles are at least
1 km away from any training or validation tile.

### The starter

`/app/methods/main/` holds a deliberately plain baseline: an EfficientNet-B0 encoder with
an FPN decoder and one output channel, trained with an L1 loss on random crops of
the 1,000 labelled tiles.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one height map per tile
python3 evaluate.py <pred_dir> <set_dir>     # score, MAE and other error measures against heights you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the data is used, self-supervised pretraining, pseudo-labelling and
self-training on the unlabelled tiles, classical or GIS processing, your own tools and
scripts, ensembling, test-time augmentation and post-processing. You may use any checkpoint
in `/opt/checkpoints` and any code in `/opt/reference`.

You may not:

- obtain the validation images, or the validation or test heights, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any height data other than the 1,000 height maps provided;
- edit the 1,000 provided height maps and masks. Heights you create for other tiles, by any means, are yours to make and change.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 7,369 validation tiles are not in your container: neither their images nor their heights.
To measure a model on them, submit your pipeline to the self-check. It runs the pipeline
exactly the way the final grader will (see "What you submit"), on the validation tiles
instead of the test tiles, and scores the height maps:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation tiles, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
selfcheck --cancel [<n>]      # stop the check that is running (it ends as failed, nothing is scored)
```

The same is available as three tools, `selfcheck_submit`, `selfcheck_result` and
`selfcheck_cancel`. `selfcheck_submit` takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **2 hours 9 minutes** for the 7,369
  tiles (the grader's 4 hours, scaled from 13,675 tiles to 7,369); height maps written by then are scored.
- A check returns the score (`score` = 1 - MAE / 8, never below 0, higher is better), the mean absolute
  error in metres (`mae_m`), the root mean square error, the bias, a normalised error, the
  IoU of tree cover (height of 2 m or more), the mean absolute error within each range of
  true height (0-2, 2-5, 5-10, 10-15, 15-20, 20-30 and 30-60 m), how the run ended, how long
  it took and the end of its output. A missing or
  unreadable height map is scored with an error of 60 m on every scored pixel of its tile.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 2 (1 cm of MAE). It uses the same GPUs as your container, so a check and a
  training run slow each other down.
- Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a model is. Using it to work out the
validation heights or to get at the validation images, for example with pipelines that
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

- `<input_dir>` holds the hidden test tiles: 13,675 TIFFs `<id>.tif` like the training
  images, from other places in France and the same three years.
- For every tile `<input_dir>/<id>.tif`, write `<output_dir>/<id>.png`: a single-channel
  16-bit PNG of 667 x 667 pixels, each pixel the predicted height in decimetres.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Height maps written by then are scored; any tile without
  a valid one gets an error of 60 m on every scored pixel.

The MAE is the mean absolute difference, in metres, between predicted and true height over
all scored pixels of all test tiles (the pixels of the hidden masks). Predictions are clipped
to the range 0-60 m first. The score is 1 - MAE / 8, or 0 when the MAE is above 8 m. It is the same computation the
self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
