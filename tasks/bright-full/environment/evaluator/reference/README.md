# Reference source code in /opt/reference

Source trees only (no git history), pinned by commit. The same files sit at the same
paths when your submission is graded.

| Path | What | Commit | License |
|---|---|---|---|
| `dinov3/` | Official DINOv3 repository (`facebookresearch/dinov3`): model definitions (`dinov3/models`, `dinov3/layers`), self-supervised training code (`dinov3/train`, `dinov3/loss`, `dinov3/configs/train`), evaluation code including segmentation (`dinov3/eval/segmentation`) | `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License, see `dinov3/LICENSE.md` |
| `dinov2/` | Official DINOv2 repository (`facebookresearch/dinov2`): model definitions, self-supervised training code (`dinov2/train`, `dinov2/configs/train`), evaluation code including segmentation (`dinov2/eval/segmentation`, `dinov2/eval/segmentation_m2f`) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | Apache-2.0, see `dinov2/LICENSE` |
| `bright/` | The BRIGHT benchmark (`ChenHongruixuan/BRIGHT`), `bda_benchmark/`: training and inference scripts for UNet, SiamAttnUNet, SiamCRNN, DeepLabV3+ and DamageFormer (`script/standard_ML`, `model/`), the Lovász-softmax loss and the metrics (`util_func/`), cross-event adaptation and semi-supervised code (`script/cross_event`); `merge_geotiff.py`, `crop_by_sar.py`, `tutorial.md` | `59269142f3a3550320513e362692732f46486985` | Apache-2.0, see `bright/LICENSE` |
| `ChangeMamba/` | ChangeMamba (`ChenHongruixuan/ChangeMamba`): VMamba-based change detection and damage assessment, including the BRIGHT model `ChangeMambaMMBDA` and its training script `changedetection/script/train_MambaBDA_bright.py` (recipe in `changedetection/sh_file/train_MMBDA_BRIGHT.sh`); the `selective_scan` kernel source in `kernels/` | `9ce9cec13f9ea14bc0ad91f071577ec9b3a97983` | Apache-2.0, see `ChangeMamba/LICENSE` |
| `torchange/` | torchange (`Z-Zheng/pytorch-change-models`): ChangeOS, ChangeStar, ChangeStar2, ChangeSparse, ChangeMask and others; a BRIGHT project in `examples/example_project` and BRIGHT metrics in `torchange/metrics/bright.py` | `190b07a2eb4c389a5dc3f72802c67f428cdfd6b7` | Apache-2.0, see `torchange/LICENSE` |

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

About the three building-damage code bases:

- **The lists of validation and test pairs are removed** (`bda_benchmark/dataset/splitname/`
  and the other split files in `bright/`, `changedetection/datasets/data_name_list/BRIGHT/` in
  `ChangeMamba/`), with the figures and the parts of the BRIGHT repository about other tasks
  (`umim_benchmark/`, `umcd_benchmark/`, `cvprw26/`). Scripts that read those lists need lists
  you make from your own data.
- **No trained model comes with them.** Their scripts expect checkpoints trained on BRIGHT or
  xBD at paths that do not exist here; none is provided. Their encoders' ImageNet weights are
  in `/opt/checkpoints` (ResNet, Swin-T, VMamba-T); see its `README.md`.
- **ChangeMamba**: the `selective_scan` kernels it imports (`selective_scan_cuda_core`,
  `selective_scan_cuda_oflex`, `selective_scan_cuda_ndstate`) are installed, built from
  `ChangeMamba/kernels/selective_scan` for sm_80, sm_90 and sm_100 (plus compute_100 PTX)
  with three changes for CUDA 13: sm_80-100 instead of sm_70-90, C++20 instead of C++17, and `cub::LaneId()` / `cub::CTA_SYNC()`
  (removed from CUDA 13's CUB) replaced by `threadIdx.x % 32` / `__syncthreads()`. Its
  requirements pin `timm==0.4.12`; it runs with the installed timm (1.0). `mamba-ssm` is not
  installed and not needed.
- **torchange** is source only, not installed as a package, and its BRIGHT dataset class reads
  from the Hugging Face hub, which is not reachable here: point it at local files. It also
  depends on `ever-beta`, which is not installed.
- **BRIGHT**: its scripts download torchvision ImageNet weights with `pretrained=True`; with
  `TORCH_HOME=/opt/checkpoints/torch` the ResNet and Swin-T ones are found locally.
