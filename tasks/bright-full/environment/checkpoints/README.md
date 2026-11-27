# Pretrained checkpoints in /opt/checkpoints

**Every checkpoint here is an encoder (a backbone).** There is no pretrained decoder and
no segmentation head anywhere in this environment: whatever turns encoder features into
the 4 damage classes has to be built and trained by you. (The starter's FPN decoder is
trained from scratch as well; only its two EfficientNet-B0 encoders start from these weights.)
Nothing here was trained on building, damage or change data.

Everything loads without network access. `SHA256SUMS` lists every file. The same files sit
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
| `efficientnet_b0_rwightman-7f5810bc.pth` | EfficientNet-B0, IMAGENET1K_V1 (the starter's encoders) | `torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")` | 24 / 40 / 112 / 320 |
| `swin_t-704ceda3.pth` | Swin-T, IMAGENET1K_V1 | `torchvision.models.swin_t(weights="IMAGENET1K_V1")` | 96 / 192 / 384 / 768 |

All of them expect the ImageNet normalisation, mean (0.485, 0.456, 0.406) and std
(0.229, 0.224, 0.225). `TORCH_HOME` is set to `/opt/checkpoints/torch`, so the calls above
find their files locally. ResNet feature maps come from `layer1` .. `layer4`; for
EfficientNet-B0 see how `/app/methods/main/model.py` taps `features[2]`, `[3]`, `[5]`, `[7]`.
Swin-T's stages are `features[1]`, `[3]`, `[5]`, `[7]`; their outputs are channels-last
(N, H, W, C). (The BRIGHT benchmark's DamageFormer and torchange's ChangeOS / ChangeStar use
this Swin-T.)

## VMamba-T (ImageNet-1k)

`vmamba/vssm_tiny_0230_ckpt_epoch_262.pth`: the VMamba-T classifier trained on ImageNet-1k
(VMamba's release `#v2cls`, MIT licence), the encoder ChangeMamba's BRIGHT model (MambaBDA)
starts from. Its state dict is under the key `model`. It loads into ChangeMamba's
`Backbone_VSSM` built with the config `configs/vssm1/vssm_tiny_224_0229flex.yaml`; the
`selective_scan` kernels it needs are installed:

```python
import sys
sys.path.insert(0, "/opt/reference/ChangeMamba")
from types import SimpleNamespace
from changedetection.configs.config import get_config
from changedetection.script.script_utils import get_vssm_kwargs
from changedetection.models.builders import build_backbone

cfg = get_config(SimpleNamespace(cfg="/opt/reference/ChangeMamba/changedetection/configs/vssm1/vssm_tiny_224_0229flex.yaml", opts=None))
enc = build_backbone(pretrained="/opt/checkpoints/vmamba/vssm_tiny_0230_ckpt_epoch_262.pth", **get_vssm_kwargs(cfg)).cuda()
feats = enc(x)          # x: (N, 3, H, W) on the GPU, ImageNet normalisation; 4 maps at strides 4 / 8 / 16 / 32
```

Read the load report it prints: it lists the keys that matched and any that did not.

## Reference code

The official DINOv3 and DINOv2 source repositories are in `/opt/reference` (see its
`README.md`). Their own model classes use different parameter names from the
`transformers`-format weights above, so load the weights as shown here.
