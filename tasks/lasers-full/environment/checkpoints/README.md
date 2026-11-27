# Pretrained checkpoints in /opt/checkpoints

Two groups: vision encoders (backbones without any decoder or head), described first, and
complete general-purpose models (vision-language models and SAM 2.1), described at the end.

Everything loads without network access. `SHA256SUMS` lists every file of the vision encoders; the vision-language models and SAM 2.1 are not in it. The same files sit
at the same paths when your submission is graded.

## Vision transformers (Hugging Face `transformers` format)

| | DINOv3 ViT-L/16 SAT-493M | DINOv2 ViT-L/14 |
|---|---|---|
| Path | `hf/dinov3-vitl16-pretrain-sat493m/` | `hf/dinov2-large/` |
| Pretraining | self-supervised, on 493M satellite images | self-supervised, on natural images (LVD-142M) |
| Class | `DINOv3ViTModel` | `Dinov2Model` |
| Parameters | 303M | 304M |
| Layers / width / heads | 24 / 1024 / 16 | 24 / 1024 / 16 |
| Patch size | 16 | 14 |
| Tokens out | 1 CLS + 4 register + (H/16)(W/16) patch | 1 CLS + (H/14)(W/14) patch |
| Input normalisation (mean / std, RGB in 0..1) | (0.430, 0.411, 0.296) / (0.213, 0.156, 0.143) | (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225) |

Note the DINOv3 SAT-493M normalisation: it is **not** the ImageNet one. Each directory's
`preprocessor_config.json` holds these numbers; `config.json` holds the architecture.

```python
import torch
from transformers import AutoModel

enc = AutoModel.from_pretrained("/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m")
x = torch.randn(1, 3, 512, 512)                      # normalised RGB; H and W multiples of 16
out = enc(pixel_values=x, output_hidden_states=True)
skip = 1 + enc.config.num_register_tokens            # CLS + register tokens come first
feat = out.last_hidden_state[:, skip:, :]            # (1, 32*32, 1024)
feat = feat.transpose(1, 2).reshape(1, 1024, 32, 32) # a 1/16-resolution feature map
# out.hidden_states is a tuple of 25 tensors (embeddings + each of the 24 layers), for
# decoders that want features from several depths.
```

For DINOv2 use `"/opt/checkpoints/hf/dinov2-large"`, inputs that are multiples of 14, and
`skip = 1` (it has no register tokens).

## Convolutional encoders (torchvision format)

These are ImageNet-1k classifiers. Their last layer (`fc` / `classifier`) is the 1000-way
ImageNet head, which is of no use here; the convolutional stages before it are the encoder.

| File under `torch/hub/checkpoints/` | Model | Load with | Channels at stride 4 / 8 / 16 / 32 |
|---|---|---|---|
| `resnet18-f37072fd.pth` | ResNet-18, IMAGENET1K_V1 | `torchvision.models.resnet18(weights="IMAGENET1K_V1")` | 64 / 128 / 256 / 512 |
| `resnet34-b627a593.pth` | ResNet-34, IMAGENET1K_V1 | `torchvision.models.resnet34(weights="IMAGENET1K_V1")` | 64 / 128 / 256 / 512 |
| `resnet50-0676ba61.pth` | ResNet-50, IMAGENET1K_V1 | `torchvision.models.resnet50(weights="IMAGENET1K_V1")` | 256 / 512 / 1024 / 2048 |
| `resnet50-11ad3fa6.pth` | ResNet-50, IMAGENET1K_V2 | `torchvision.models.resnet50(weights="IMAGENET1K_V2")` | 256 / 512 / 1024 / 2048 |
| `resnet101-63fe2227.pth` | ResNet-101, IMAGENET1K_V1 | `torchvision.models.resnet101(weights="IMAGENET1K_V1")` | 256 / 512 / 1024 / 2048 |
| `resnet101-cd907fc2.pth` | ResNet-101, IMAGENET1K_V2 | `torchvision.models.resnet101(weights="IMAGENET1K_V2")` | 256 / 512 / 1024 / 2048 |
| `efficientnet_b0_rwightman-7f5810bc.pth` | EfficientNet-B0, IMAGENET1K_V1 | `torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")` | 24 / 40 / 112 / 320 |

All of them expect the ImageNet normalisation, mean (0.485, 0.456, 0.406) and std
(0.229, 0.224, 0.225). `TORCH_HOME` is set to `/opt/checkpoints/torch`, so the calls above
find their files locally. ResNet feature maps come from `layer1` .. `layer4`; for
EfficientNet-B0 they are `features[2]`, `[3]`, `[5]`, `[7]`.

## Reference code

The official DINOv3 and DINOv2 source repositories are in `/opt/reference` (see its
`README.md`). Their own model classes use different parameter names from the
`transformers`-format weights above, so load the weights as shown here.

## Vision-language and segmentation models (Hugging Face `transformers` format)

| Directory under `hf/` | Model | Size on disk | Notes |
|---|---|---|---|
| `Qwen3-VL-2B-Instruct/` | Qwen3-VL 2B | 4 GB | General vision-language model; answers in text and can write bounding boxes. |
| `Qwen3-VL-4B-Instruct/` | Qwen3-VL 4B | 8 GB | |
| `Qwen3-VL-8B-Instruct/` | Qwen3-VL 8B | 17 GB | |
| `sam2.1-hiera-base-plus/` | SAM 2.1 Hiera Base+ | 0.6 GB | Promptable segmentation: masks from boxes or points. The starter uses it as it is. |
| `sam2.1-hiera-large/` | SAM 2.1 Hiera Large | 1.7 GB | |

Unlike the encoders above, these are complete models. None of them was trained for this task.
`/app/methods/main/common.py` and `predict.py` show how to load and call them
(`AutoModelForImageTextToText`, `Sam2Model`); `peft` is installed for fine-tuning.
The SAM 2.1 directories also hold the original checkpoint (`*.pt`) and its config; the `sam2`
Python package those are written for is not installed, so load SAM 2.1 through `transformers`
as the starter does. These five directories are not listed in `SHA256SUMS`.
