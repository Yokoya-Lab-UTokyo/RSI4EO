# Reference source code in /opt/reference

Source trees only (no git history), pinned by commit. The same files sit at the same
paths when your submission is graded.

| Path | What | Commit | License |
|---|---|---|---|
| `dinov3/` | Official DINOv3 repository (`facebookresearch/dinov3`): model definitions (`dinov3/models`, `dinov3/layers`), self-supervised training code (`dinov3/train`, `dinov3/loss`, `dinov3/configs/train`), evaluation code including segmentation (`dinov3/eval/segmentation`) | `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License, see `dinov3/LICENSE.md` |
| `dinov2/` | Official DINOv2 repository (`facebookresearch/dinov2`): model definitions, self-supervised training code (`dinov2/train`, `dinov2/configs/train`), evaluation code including segmentation (`dinov2/eval/segmentation`, `dinov2/eval/segmentation_m2f`) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | Apache-2.0, see `dinov2/LICENSE` |
| `detectron2/` | Detectron2 (`facebookresearch/detectron2`), the commit the installed `detectron2` 0.6 wheel was built from: configs, `projects/` (ViTDet, PointRend, ...), `tools/` (including `convert-torchvision-to-d2.py`), none of which the wheel ships | `02b5c4e295e990042a714712c21dc79b731e8833` | Apache-2.0, see `detectron2/LICENSE` |
| `mmdetection/` | MMDetection 3.3.0 (`open-mmlab/mmdetection`, tag `v3.3.0`), the installed `mmdet` version: the full `configs/` and `projects/` (the pip package carries only some configs and no `projects/`) | `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a` | Apache-2.0, see `mmdetection/LICENSE` |

Things to know before building on them:

- **The weights in `/opt/checkpoints/hf` are in `transformers` format.** Their parameter
  names differ from the ones these repositories' own model classes use (for example
  `layer.0.attention.k_proj.weight` there, `blocks.0.attn.qkv.weight` here), so the
  repositories' loaders (`torch.hub.load(<repo>, ..., source="local", weights=<file>)`)
  do not accept those files as they are. `transformers.AutoModel.from_pretrained(...)`
  loads them directly; see `/opt/checkpoints/README.md`.
- **There is no network.** The hub entry points download weights by default
  (`pretrained=True`), which fails here; pass `pretrained=False` to build a model.
- **What runs here and what does not.** Installed: omegaconf, torchmetrics, submitit,
  termcolor, ftfy, fvcore, iopath, and for detection mmcv 2.2.0, mmengine 0.11.0rc3,
  mmdet 3.3.0 and detectron2 0.6. Not installed: xformers, mmsegmentation, cuml.
  - DINOv3: the model definitions, `dinov3.train` and `dinov3.eval.segmentation` import.
  - DINOv2: the model definitions import and build. `dinov2.train` refuses to import
    without xformers, and `dinov2.eval.segmentation` needs mmcv 1.x and mmsegmentation; read
    them as reference.
- To import from a repository: `sys.path.insert(0, "/opt/reference/dinov3")`.

## Detection frameworks

- **No model zoo.** The MMDetection and Detectron2 model zoos (COCO-trained detectors) are
  not here, there is no network to fetch them, and pretrained detection heads are not part
  of this task: build detectors from the encoders in `/opt/checkpoints` and train the rest.
- **MMDetection.** `mmdet` 3.3.0 checks for `mmcv < 2.2.0`; that bound was raised by one
  line so it accepts the installed mmcv 2.2.0. Configs: `/opt/reference/mmdetection/configs`
  (or the copies inside the `mmdet` package, `mmdet/.mim/configs`). ImageNet backbones load
  offline: `init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')` (or
  `resnet101`) resolves to the file in `/opt/checkpoints/torch/hub/checkpoints`. For
  EfficientNet-B0 give the path itself
  (`/opt/checkpoints/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`):
  `torchvision://efficientnet_b0` names a file that is not here, and mmdet's own EfficientNet
  backbone uses different parameter names from torchvision's.
- **Detectron2.** Its ImageNet backbones (`detectron2://ImageNetPretrained/...`) need the
  network. Convert a torchvision ResNet instead:
  `python3 /opt/reference/detectron2/tools/convert-torchvision-to-d2.py
  /opt/checkpoints/torch/hub/checkpoints/resnet50-0676ba61.pth r50.pkl`, then set
  `MODEL.WEIGHTS=r50.pkl`, `MODEL.RESNETS.STRIDE_IN_1X1=False`, `INPUT.FORMAT=RGB` and the
  ImageNet `MODEL.PIXEL_MEAN` / `PIXEL_STD` (in 0..255 units). Lazy configs (ViTDet) are in
  `/opt/reference/detectron2/projects/ViTDet/configs` and `.../configs/common`.
- To import from a source tree instead of the installed packages, put it first on
  `sys.path`; usually the installed packages are what you want.
