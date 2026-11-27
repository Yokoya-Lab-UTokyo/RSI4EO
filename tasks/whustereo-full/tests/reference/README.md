# Reference source code in /opt/reference

Source trees only (no git history), pinned by commit. The same files sit at the same
paths when your submission is graded.

| Path | What | Commit | License |
|---|---|---|---|
| `dinov3/` | Official DINOv3 repository (`facebookresearch/dinov3`): model definitions (`dinov3/models`, `dinov3/layers`), self-supervised training code (`dinov3/train`, `dinov3/loss`, `dinov3/configs/train`), evaluation code including segmentation (`dinov3/eval/segmentation`) | `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License, see `dinov3/LICENSE.md` |
| `dinov2/` | Official DINOv2 repository (`facebookresearch/dinov2`): model definitions, self-supervised training code (`dinov2/train`, `dinov2/configs/train`), evaluation code including segmentation (`dinov2/eval/segmentation`, `dinov2/eval/segmentation_m2f`) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | Apache-2.0, see `dinov2/LICENSE` |
| `WHU-Stereo/` | The dataset's repository (`Sheng029/WHU-Stereo`): TensorFlow implementations of StereoNet, PSMNet and HMSM-Net (model, data reading, evaluation) as its authors trained them on this dataset. The trained weights (`*.h5`) are removed | `2acd287564911b1aa8e8e1aa63343f76f9f2eed5` | none stated |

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
  termcolor, ftfy, fvcore, iopath. Not installed: xformers, mmcv / mmsegmentation, cuml,
  TensorFlow.
  - DINOv3: the model definitions, `dinov3.train` and `dinov3.eval.segmentation` import.
  - DINOv2: the model definitions import and build. `dinov2.train` refuses to import
    without xformers, and `dinov2.eval.segmentation` needs mmcv; read them as reference.
  - WHU-Stereo: TensorFlow / Keras code, which does not run here; read it as reference. The
    starter in `/app/methods/main` is its StereoNet ported to PyTorch. Its `evaluation.py` is
    the dataset's metric; the task's own scoring is in `/app/methods/main/task_metric.py`.
- To import from a repository: `sys.path.insert(0, "/opt/reference/dinov3")`.
