"""Write one height map (single-channel 16-bit PNG, 667 x 667, decimetres) per tile in a folder."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import list_ids, read_image, to_tensor
from model import EfficientNetFPN

STRIDE = 32     # the encoder downsamples by 32, so tiles are padded up to a multiple of it


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder of 4-band tiles")
    ap.add_argument("--output", required=True, help="folder to write <tile id>.png into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = EfficientNetFPN(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = list_ids(args.input)
    for tile in tiles:
        x = to_tensor(read_image(Path(args.input) / f"{tile}.tif")).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % STRIDE, 0, -h % STRIDE), mode="reflect")
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            metres = model(x)[0, :h, :w].float()
        dm = (metres.clamp(0, 60) * 10).round().to(torch.int32).cpu().numpy().astype(np.uint16)
        Image.fromarray(dm).save(out_dir / f"{tile}.png")
    print(f"wrote {len(tiles)} height maps to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
