# WHU-Stereo disparity estimation from satellite stereo pairs

Build the best stereo-matching model you can for GaoFen-7 satellite stereo pairs, using
**1,220 labelled pairs**, several pretrained encoders, 4 GPUs and 12 hours.

**What you submit must be a deep-learning model**: the disparities have to be predicted by a
neural network you trained (an ensemble of networks is fine). Classical stereo matching or other
processing may support it, for example to make pseudo-labels or as pre- and post-processing,
but may not replace it.

Your score is **1 - D1** of your model's disparities on a hidden test set you never see, where
D1 is the share of scored pixels whose disparity is off by more than 3 pixels. Higher is better.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/inputs/left/<id>.tif`, `/app/data/train/inputs/right/<id>.tif` | The 1,220 training pairs. |
| `/app/data/train/labels/<id>.tif` | The ground-truth disparity of the left image of every training pair. |
| `/app/data/train/cities.json` | The city of every training pair. |
| `/app/data/unlabelled/left/<id>.tif`, `/app/data/unlabelled/right/<id>.tif` | 233 further pairs from the same release, without ground truth. |
| Validation pairs | 122 of them, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0), all pretrained on 3-channel RGB images. There are no pretrained stereo-matching weights. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | The official DINOv3 and DINOv2 source repositories, and `WHU-Stereo/`: the dataset's own TensorFlow implementations of StereoNet, PSMNet and HMSM-Net with their evaluation code (no weights; TensorFlow is not installed, so read them as code). See its `README.md`. |
| Python packages | PyTorch, torchvision, transformers, timm, segmentation-models-pytorch, GDAL, rasterio, tifffile, OpenCV, scikit-image, scikit-learn, SciPy, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, and SAGA, usable without a display: `qgis_process`, PyQGIS (`import qgis`), `saga_cmd`. `qgis_process plugins enable grassprovider` adds the GRASS algorithms. |

The data is WHU-Stereo. Each pair is two 1024 x 1024 epipolar images cut from GaoFen-7
panchromatic stereo imagery: the left image from the backward-looking camera (0.65 m), the right
image from the forward-looking camera (0.8 m), resampled so that matching points lie on the same
row. Images are single-band 16-bit TIFFs (`uint16`, no georeferencing). The training pairs
come from four Chinese cities: Shaoguan, Kunming, Yingde and Qichun (`cities.json`). The
unlabelled pairs come from these and four further cities.

A disparity map is a single-band `float32` TIFF of 1024 x 1024 pixels, aligned with the left
image: the disparity `d` of a left pixel at column `x` means its match in the right image is at
column `x - d` of the same row. True disparities come from airborne LiDAR; pixels without a
valid LiDAR value hold -999. Only pixels whose true disparity is in **[-128, 64)** are scored
(about 70% of all pixels; the few true values outside that range are not scored either).

To look at an image yourself, convert it to an 8-bit PNG first (for example with a percentile
stretch); the image viewer does not read 16-bit TIFF.

### The starter

`/app/methods/main/` holds a deliberately plain baseline: StereoNet, the first of the dataset's
reference networks, ported to PyTorch. A shared CNN extracts features at 1/8 resolution, a
difference cost volume over disparities -16 to 7 at that resolution is filtered by 3-D
convolutions and turned into a disparity by a soft argmin, and three refinement stages bring it
back to full resolution. It is trained from scratch with a smooth L1 loss on whole pairs, on
one GPU.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one disparity map per pair
python3 evaluate.py <pred_dir> <set_dir>     # score, D1, EPE against disparities you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture, loss, optimiser, schedule,
augmentation, how the unlabelled pairs are used, self-supervised pretraining, pseudo-labelling
and self-training, classical matching as a helper, your own tools and scripts, ensembling,
test-time augmentation and post-processing. You may use any checkpoint in `/opt/checkpoints`
and any code in `/opt/reference`.

You may not:

- obtain the validation images, or the validation or test disparities, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the disparities provided;
- edit the provided disparity files;
- write labels, masks or answers yourself by looking at images;
- during a self-check or grading run, train or update any model weight or stored statistic on its inputs, or use one input sample when predicting another;
- during a self-check or grading run, use file names, geographic coordinates or pixel hashes to find the same object in a training sample and copy its labels.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 122 validation pairs are not in your container: neither their images nor their
disparities. To measure a model on them, submit your pipeline to the self-check. It runs the
pipeline exactly the way the final grader will (see "What you submit"), on the validation
pairs instead of the test pairs, and scores the disparity maps:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation pairs, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
selfcheck --cancel [<n>]      # stop the check that is running (it ends as failed, nothing is scored)
```

The same is available as three tools, `selfcheck_submit`, `selfcheck_result` and
`selfcheck_cancel`. `selfcheck_submit` takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **1 hour 10 minutes** for the 122
  pairs (the grader's 4 hours, scaled from 415 pairs to 122); maps written by then are scored.
- A check returns the score (`score` = 1 - D1, higher is better), D1 (`d1`), the end-point error
  in pixels (`epe`), the shares of pixels off by more than 1 and 2 pixels, D1 and EPE per city,
  how the run ended, how long it took and the end of its output. A missing or unreadable map
  counts every scored pixel of its pair as wrong.
- One check runs at a time; `selfcheck --cancel` (the `selfcheck_cancel` tool) stops one that is stuck or no
  longer worth waiting for. The score is returned to 4 decimals and its breakdown to 3. It uses the same GPUs as your container, so a check and a
  training run slow each other down.
- Every answer carries a clock: the session time used and left.
- Every check is logged with its time and outcome.

The validation pairs come from the same four cities as the training pairs. The test pairs come
from those four cities and from two more, Wuhan and Hengyang (42 of the 415 pairs), that have no
pair in the training or validation sets.

The self-check is there to tell you how good a model is. Using it to work out the
validation disparities or to get at the validation images, for example with pipelines that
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
  `left/<id>.tif` and `right/<id>.tif` for 415 pairs, nothing else.
- For every pair, write `<output_dir>/<id>.tif`: a single-band TIFF of 1024 x 1024 pixels with the
  disparity of every pixel of the left image (`float32` is expected; other numeric types are read
  as numbers).
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Maps written by then are scored; any pair without a valid map
  counts as entirely wrong.

D1 is computed over all scored pixels of all test pairs pooled together (not averaged per
pair): the number of scored pixels with |predicted - true disparity| > 3, divided by the number
of scored pixels. A non-finite predicted value counts as wrong. The score is 1 - D1. It is the
same computation the self-check uses.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
