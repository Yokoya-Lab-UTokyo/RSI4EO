# BRIGHT building-damage assessment from optical and SAR images, from 14 labelled pairs

Build the best model you can that maps, pixel by pixel, which buildings a disaster left
intact, damaged or destroyed. Each sample is a pair: a sub-metre optical image taken before
the disaster and a SAR image taken after it, on the same grid. You start from only
**14 labelled pairs**, one from each of the 14 disasters. You also have the other 2,904 training
pairs without labels, several pretrained encoders, 4 GPUs and 12 hours.

**What you submit must be a deep-learning model**: the masks have to be predicted by a
neural network you trained (an ensemble of networks is fine). Classical or GIS processing
may support it, for example as pre- and post-processing, but may not replace it.

Your score is the mean IoU over the four classes of your model's predictions on a hidden
test set you never see.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/pre/*.tif`, `/app/data/train/post/*.tif`, `/app/data/train/labels/*.tif` | The 14 labelled pairs, one per disaster event: for each name, the pre-event optical image, the post-event SAR image and the label. Each of them contains all four classes. |
| `/app/data/unlabeled/pre/*.tif`, `/app/data/unlabeled/post/*.tif` | 2,904 pairs with no labels, from the same 14 events. |
| Validation pairs | 450 of them, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/data/classes.json` | Class ids and names. |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0, Swin-T, VMamba-T). There is no pretrained decoder, segmentation head or change-detection model, and nothing trained on damage or building data. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | Source code for reference: the official DINOv3 and DINOv2 repositories, and three building-damage code bases: the BRIGHT benchmark code (UNet, SiamAttnUNet, SiamCRNN, DeepLabV3+, DamageFormer, Lovász loss), ChangeMamba (MambaBDA) and torchange (ChangeOS, ChangeStar). See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, timm, segmentation-models-pytorch, kornia, GDAL, rasterio, geopandas, shapely, pyproj, pyogrio, xarray, rioxarray, dask, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. The `selective_scan` CUDA kernels that VMamba and ChangeMamba need are built and installed. Nothing can be installed from the network. |
| CUDA compiler | `nvcc` (CUDA 13.0, at `$CUDA_HOME/bin/nvcc`) and ninja, so `torch.utils.cpp_extension` can build CUDA extensions. A compiled extension your pipeline needs must be inside `/app/methods/main` to exist when it is graded. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display: `qgis_process`, PyQGIS (`import qgis`), `saga_cmd`. `qgis_process plugins enable grassprovider` adds the GRASS algorithms. ESA SNAP is not installed; the SAR images are already processed, see below. |

A pair's three files share its name, `<event>_<id>`, where the event is one of the 14
disasters (for example `turkey-earthquake`, `la_palma-volcano`, `ukraine-conflict`). Every
event occurs in the training, validation and test pairs. All images are 1024 x 1024 pixels
at 0.3-1 m per pixel, GeoTIFFs that carry their georeferencing (a UTM zone, or EPSG:4326),
so neighbouring images of one event can be placed side by side.

- **Pre-event optical** (`pre/`): 8-bit RGB, from Maxar Open Data, NOAA and IGN.
- **Post-event SAR** (`post/`): one band, 8-bit amplitude (VV or HH) from Capella and Umbra,
  already calibrated, terrain-corrected and co-registered to the optical image's grid (the
  residual misalignment is about 1 pixel). The brightness range differs a lot between
  events and sensors. Tall buildings are displaced in SAR by the side-looking geometry
  (layover), which no co-registration removes.
- In both images, `0` marks pixels outside the sensor's coverage.

Labels are single-band 8-bit GeoTIFFs, one class id per pixel:

| id | class | share of the labelled training pixels |
|---|---|---|
| 0 | background (no building) | 75.2 % |
| 1 | intact building | 10.2 % |
| 2 | damaged building | 5.1 % |
| 3 | destroyed building | 9.5 % |

Every pixel is labelled and **every class is scored, background included**: there is no
ignore value.

### The starter

`/app/methods/main/` holds a deliberately plain baseline: two EfficientNet-B0 encoders, one
for the optical image and one for the SAR image (its band repeated to three channels), whose
features are concatenated at each scale and decoded by an FPN; trained with cross-entropy on
random crops of the 14 labelled pairs.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one mask per pair
python3 evaluate.py <pred_dir> <label_dir>     # mIoU and per-class IoU against labels you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the data is used, pseudo-labelling and self-training on the unlabelled
pairs, classical computer-vision or GIS processing, your own
tools and scripts, ensembling, test-time augmentation and post-processing. You may use any
checkpoint in `/opt/checkpoints` and any code in `/opt/reference`.

You may not:

- obtain the validation images, or the validation or test labels, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the 14 pairs provided;
- edit the 14 provided label files. Pseudo-labels you create for other pairs are yours to make and change.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 450 validation pairs are not in your container: neither their images nor their labels.
To measure a model on them, submit your pipeline to the self-check. It runs the pipeline
exactly the way the final grader will (see "What you submit"), on the validation pairs
instead of the test pairs, and scores the masks:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation pairs, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
```

The same is available as two tools, `selfcheck_submit` and `selfcheck_result`. The tool
takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **2 hours 3 minutes** for the 450
  pairs (the grader's 4 hours, scaled from 878 pairs to 450); masks written by then are scored.
- A check returns the mean IoU over the 4 classes, the IoU of each class, the
  damage-assessment F1 scores the BRIGHT benchmark also reports (building localisation F1,
  per-damage-class F1 and their combination; for diagnosis only, they are not the score),
  how the run ended, how long it took, the end of its output, and the session time used and
  left. A missing or unreadable mask is scored as entirely wrong.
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
during grading, and use the installed packages and kernels). Nothing else from your container
exists during grading: not `/app/data`, not `/app/submissions`, not the self-check, and
nothing you installed or wrote outside `/app/methods/main`.

The grader runs, once:

```
/app/methods/main/run.sh <input_dir> <output_dir>
```

`run.sh` must be a regular file. It is executed as written if it starts with a `#!` line,
and by `bash` otherwise.

- `<input_dir>` holds the hidden test pairs: 878 pairs laid out like the training data,
  `<input_dir>/pre/<name>.tif` and `<input_dir>/post/<name>.tif`, from the same 14 events.
- For every pair, write `<output_dir>/<name>.png`: a single-channel 8-bit PNG with the
  images' height and width, each pixel a class id 0-3.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Masks written by then are scored; any pair without a
  valid mask counts as entirely wrong.

The score is the mean, over the 4 classes, of intersection-over-union computed across all
test pixels: the same computation the self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
