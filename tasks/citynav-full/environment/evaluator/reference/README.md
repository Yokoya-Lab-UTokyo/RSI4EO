# Reference source code in /opt/reference

Source trees only (no git history), pinned by commit. The same files sit at the same
paths when your submission is graded.

| Path | What | Commit | License |
|---|---|---|---|
| `dinov3/` | Official DINOv3 repository (`facebookresearch/dinov3`): model definitions (`dinov3/models`, `dinov3/layers`), self-supervised training code (`dinov3/train`, `dinov3/loss`, `dinov3/configs/train`), evaluation code including segmentation (`dinov3/eval/segmentation`) | `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License, see `dinov3/LICENSE.md` |
| `dinov2/` | Official DINOv2 repository (`facebookresearch/dinov2`): model definitions, self-supervised training code (`dinov2/train`, `dinov2/configs/train`), evaluation code including segmentation (`dinov2/eval/segmentation`, `dinov2/eval/segmentation_m2f`) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | Apache-2.0, see `dinov2/LICENSE` |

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
  termcolor, ftfy, fvcore, iopath. Not installed: xformers, mmcv / mmsegmentation, cuml.
  - DINOv3: the model definitions, `dinov3.train` and `dinov3.eval.segmentation` import.
  - DINOv2: the model definitions import and build. `dinov2.train` refuses to import
    without xformers, and `dinov2.eval.segmentation` needs mmcv; read them as reference.
- To import from a repository: `sys.path.insert(0, "/opt/reference/dinov3")`.
- **Only DINOv3 and DINOv2 are here.** The source repositories of Qwen3-VL and of SAM 2 are not
  included. Both run through the installed `transformers` package; see `/opt/checkpoints/README.md`
  and the starter.
