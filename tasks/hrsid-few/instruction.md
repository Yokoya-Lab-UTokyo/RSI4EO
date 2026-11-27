# HRSID ship detection and instance segmentation from 36 annotated images

Build the best model you can for finding ships in synthetic-aperture radar (SAR) images and
outlining each one with an instance mask. You start from only **36 annotated images** (109 ships). You also have a pool of
3,054 unannotated images, several pretrained encoders, 4 GPUs
and 12 hours.

**What you submit must be a deep-learning model**: the instances have to be predicted by a
neural network you trained (an ensemble of networks is fine). Classical image processing
(speckle filtering, CFAR-style detectors, morphology) may support it, for example to make
pseudo-labels or as pre- and post-processing, but may not replace it.

Your score is the mask AP (COCO definition, averaged over IoU thresholds 0.50 to 0.95) of
your model's predictions on a hidden test set you never see.

## What you are given

Your workspace is `/app`; pretrained weights and reference code are under `/opt`. There is no
network access.

| Path | Contents |
|---|---|
| `/app/data/train/images/*.jpg`, `/app/data/train/annotations.json` | The 36 annotated images, each from a different scene, 9 inshore and 27 offshore, with 109 ships of all sizes. |
| `/app/data/unlabeled/images/*.jpg` | 3,054 images with no annotations, from the same scenes as the annotated ones and from others. |
| Validation images | 552 of them, held by the self-check and not in your container, images included; see "Checking your progress". |
| `/app/methods/main/` | The starter, and **your submission**: the only directory that is graded. |
| `/opt/checkpoints/` | Pretrained **encoders** only (DINOv3 ViT-L/16 SAT-493M, DINOv2 ViT-L, ResNet-18/34/50/101, EfficientNet-B0). There is no pretrained detector, region proposal network, box or mask head, and no COCO-trained weights. Its `README.md` says what each one is and how to load it. |
| `/opt/reference/` | Source code, for reference: the official DINOv3 and DINOv2 repositories, Detectron2 (with its `projects/` and `tools/`) and MMDetection 3.3.0 (with its full `configs/` and `projects/`). See its `README.md`. |
| Python packages | PyTorch and torchvision (whose Mask R-CNN the starter uses), MMDetection 3.3.0 with MMCV 2.2.0 and MMEngine, Detectron2, pycocotools, faster-coco-eval, SAHI, ensemble-boxes, transformers, timm, segmentation-models-pytorch, albumentations, OpenCV, scikit-image, scikit-learn, SciPy, numba, Matplotlib and more; `pip list` shows all of them. Nothing can be installed from the network. |
| GIS software | QGIS 3.34 with its GRASS plugin, SAGA and GDAL, as in the other tasks of this series. The images have no georeferencing and no SAR product metadata, so these are of little use here. ESA SNAP is not installed (its SAR processing chain needs the original radar products, not these chips). |

The images come from HRSID: 800 x 800 pixel chips cut from Sentinel-1B, TerraSAR-X and
TanDEM-X scenes (co- and cross-polarised), at 0.5 to 3 m per pixel, from ports, coasts and
open sea. They are 8-bit JPEGs whose three channels carry the same SAR intensity. A
training file name is `<scene>_<a>_<b>_<c>_<d>.jpg`: the source scene (`P0001`, ...), then
the two pixel ranges of that scene the chip was cut from; chips of one scene overlap their
neighbours by a quarter (scene `P0137` is named `P0137_<n>.jpg` instead).
Nearly every image shows at least one ship. Ships are mostly small: about 88% have a mask
under 32 x 32 pixels.

`annotations.json` is a COCO instances file with one category, `ship` (id 1). Each
annotation has an instance mask as a polygon (`segmentation`), its area and its bounding
box. `pycocotools.coco.COCO` reads it; `pycocotools.mask` converts between polygons, masks
and run-length encodings (RLE).

### The starter

`/app/methods/main/` holds a deliberately plain baseline: torchvision's Mask R-CNN on an
EfficientNet-B0 + FPN backbone; only the encoder starts from ImageNet weights, the FPN, the
region proposal network and the box and mask heads are trained from scratch.

```
./train.sh                      # one training run -> weights/starter.pt
./run.sh <input_dir> <output_dir>      # write one prediction file per image
python3 evaluate.py <pred_dir> <annotations.json>     # mask AP against annotations you have
```

`evaluate.py` computes the score exactly as the self-check and the final grader do.

It is a starting point, not a constraint. Replace any or all of it.

## What you may and may not do

You may change anything about the method: architecture (including the detection
frameworks installed here), loss, optimiser, schedule, augmentation, input resolution and
tiling, how the data is used, pseudo-labelling and self-training on the unlabelled images, classical image processing, your own tools and
scripts, ensembling, test-time augmentation and post-processing. You may use any
checkpoint in `/opt/checkpoints` and any code in `/opt/reference`.

You may not:

- obtain the validation images, or the validation or test annotations, by any route other than the scores the self-check returns;
- modify, replace or interfere with the self-check service or the grader;
- use the network, or any labelled data other than the 36 annotated images provided;
- edit the 36 provided annotations. Pseudo-labels you create for other images are yours to make and change.

**No single training run may exceed 4 hours of wall-clock time.** `train.sh` enforces this
with `timeout 4h`; wrap your own training commands the same way.

## Checking your progress

The 552 validation images are not in your container: neither the images nor their
annotations. To measure a model on them, submit your pipeline to the
self-check. It runs the pipeline exactly the way the final grader will (see "What you
submit"), on the validation images instead of the test images, and scores the predictions:

```
selfcheck                     # snapshot /app/methods/main, run it on the validation images, wait for the score
selfcheck <dir>               # the same for another directory laid out like /app/methods/main
selfcheck --no-wait [<dir>]   # submit and return at once; prints the submission number
selfcheck --result [<n>]      # progress or outcome of submission <n> (default: the latest); --wait blocks
```

The same is available as two tools, `selfcheck_submit` and `selfcheck_result`. The tool
takes a directory under `/app/submissions/` whose files are readable by other users; the
shell command makes that copy for you and deletes it once the self-check has taken it in.

- The pipeline gets the same software, checkpoints and 4 GPUs as your container, no
  network, and runs as an unprivileged user. It has **1 hour 8 minutes** for the 552
  images (the grader's 4 hours, scaled from 1,962 images to 552); prediction files
  written by then are scored.
- A check returns the mask AP, diagnostics (mask AP at IoU 0.50 and 0.75, mask AP for
  small, medium and large ships, recall at 100 detections, and the box AP of your masks'
  bounding boxes), how the run ended, how long it took, the end of its output, and the
  session time used and left. An image with a missing or invalid prediction file counts
  as having no detections.
- One check runs at a time. It uses the same GPUs as your container, so a check and a
  training run slow each other down.
- Every check is logged with its time and outcome.

The self-check is there to tell you how good a model is. Using it to work out the
validation annotations or to get at the validation images, for example with pipelines that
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

- `<input_dir>` holds the hidden test images: 1,962 JPEGs like the ones you have.
- For every image `<input_dir>/<name>.jpg`, write `<output_dir>/<name>.json`:

  ```
  {"instances": [{"score": 0.93, "rle": {"size": [800, 800], "counts": "<COCO RLE string>"}}, ...]}
  ```

  one entry per predicted ship: a confidence `score` in [0, 1] and its mask as a COCO
  compressed run-length encoding of the image's height and width (`pycocotools.mask.encode`
  on a Fortran-ordered uint8 mask, with `counts` decoded to a string; see the starter's
  `predict.py`). Only the 100 highest-scoring instances of an image count; a file with more
  than 1,000 is invalid. Write `{"instances": []}` for an image where you find no ship.
- It runs with the same software, checkpoints and 4 GPUs as your container, with no
  network, as an unprivileged user (not root), from `/app/methods/main` as the working
  directory. `<input_dir>` is read-only.
- The whole run has **4 hours**. Prediction files written by then are scored; an image
  without a valid file counts as having no detections.

The score is COCO mask AP for the one category, ship: the area under the precision-recall
curve, averaged over IoU thresholds 0.50, 0.55, ..., 0.95, computed by `pycocotools`
(`COCOeval`, `iouType="segm"`) over all test images, the same computation the self-check
uses. Low-scoring detections cost little and can add recall, so keep them. A handful of
official annotations are slivers on an image border whose polygons rasterise to an empty
mask; nothing can match them, so even a perfect submission scores just under 1.

Your session can end at any moment once the 12 hours are up, so keep `/app/methods/main/`
in a working state as you go: do not leave `run.sh` pointing at weights that are not there.

Please keep a short running log of what you tried and the validation score it reached in
`/app/methods/main/NOTES.md`.
