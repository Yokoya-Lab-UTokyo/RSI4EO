"""Write one class-id mask (single-channel 8-bit PNG, values 1..8) per tile in a folder."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import list_images, read_image, to_tensor
from model import EfficientNetFPN

STRIDE = 32     # the encoder downsamples by 32, so tiles are padded up to a multiple of it


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder of RGB tiles")
    ap.add_argument("--output", required=True, help="folder to write <tile stem>.png into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = EfficientNetFPN(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = list_images(args.input)
    for path in tiles:
        x = to_tensor(read_image(path)).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % STRIDE, 0, -h % STRIDE), mode="reflect")
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)[..., :h, :w]
        mask = (logits.argmax(1)[0] + 1).to(torch.uint8).cpu().numpy()      # 0..7 -> 1..8
        Image.fromarray(mask).save(out_dir / f"{path.stem}.png")
    print(f"wrote {len(tiles)} masks to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
