# OpenEarthMap land-cover segmentation from six labelled tiles

Build the best 8-class semantic-segmentation model you can for sub-metre aerial and
satellite imagery, starting from only **six labelled tiles**. You also have a large pool of
unlabelled tiles, several pretrained encoders, 4 GPUs and 12 hours.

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
| `/app/data/train/images/*.tif`, `/app/data/train/labels/*.png` | The 6 labelled tiles, one per continent. Together they contain all 8 classes. |
| `/app/data/unlabeled/images/*.tif` | About 4,200 tiles with no labels. |
| Validation tiles | 300 of them, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/data/classes.json` | Class ids and names. |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0). There is no pretrained decoder or segmentation head. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories (model and training code), for reference. See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, timm, segmentation-models-pytorch, GDAL, rasterio, geopandas, shapely, pyproj, pyogrio, xarray, rioxarray, dask, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display: `qgis_process`, PyQGIS (`import qgis`), `saga_cmd`. `qgis_process plugins enable grassprovider` adds the GRASS algorithms. |

Tiles are 8-bit RGB GeoTIFFs at roughly 0.2-0.5 m per pixel, from cities and countryside
around the world. Most are 1024 x 1024 or 1000 x 1000 pixels; some are smaller, down to
about 400 x 440. Most carry their georeferencing; about 8% of the tiles you can see do not. A tile's file name
starts with its region.

Labels are single-channel 8-bit PNGs, one class id per pixel:

| id | class | id | class |
|---|---|---|---|
| 1 | bareland | 5 | tree |
| 2 | rangeland | 6 | water |
| 3 | developed_space | 7 | agriculture_land |
| 4 | road | 8 | building |

`0` marks unlabelled pixels in the training labels. It is ignored when scoring, and is
never a correct prediction.

### The starter

`/app/methods/main/` holds a deliberately plain baseline: an EfficientNet-B0 encoder with
an FPN decoder, trained with cross-entropy on random crops of the six tiles.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one mask per tile
python3 evaluate.py <pred_dir> <label_dir>     # mIoU and per-class IoU against labels you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the data is used, pseudo-labelling and self-training on the unlabelled
tiles, classical computer-vision or GIS processing, your own tools and scripts, ensembling,
test-time augmentation and post-processing. You may use any checkpoint in `/opt/checkpoints`
and any code in `/opt/reference`.

You may not:

- obtain the validation images, or the validation or test labels, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the six tiles provided;
- edit the six provided label files. Pseudo-labels you create for other tiles are yours to make and change.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 300 validation tiles are not in your container: neither their images nor their labels.
To measure a model on them, submit your pipeline to the self-check. It runs the pipeline
exactly the way the final grader will (see "What you submit"), on the validation tiles
instead of the test tiles, and scores the masks:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation tiles, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
```

The same is available as two tools, `selfcheck_submit` and `selfcheck_result`. The tool
takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **2 hours 24 minutes** for the 300
  tiles (the grader's 4 hours, scaled from 500 tiles to 300); masks written by then are scored.
- A check returns the mean IoU over the 8 classes, the IoU of each class, how the run
  ended, how long it took and the end of its output. A missing or unreadable mask is
  scored as entirely wrong.
- One check runs at a time. It uses the same GPUs as your container, so a check and a
  training run slow each other down.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a model is. Using it to work out the
validation labels or to get at the validation images, for example with pipelines that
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

- `<input_dir>` holds the hidden test tiles: 500 RGB GeoTIFFs like the ones you have,
  from the same regions of the world.
- For every tile `<input_dir>/<name>.tif`, write `<output_dir>/<name>.png`: a
  single-channel 8-bit PNG with the tile's height and width, each pixel a class id 1-8.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Masks written by then are scored; any tile without a
  valid mask counts as entirely wrong.

The score is the mean, over the 8 classes, of intersection-over-union computed across all
test pixels: the same computation the self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
