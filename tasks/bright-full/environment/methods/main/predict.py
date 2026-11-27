"""Write one class-id mask (single-channel 8-bit PNG, values 0..3) per pair in a folder.

The folder holds pre/<name>.tif and post/<name>.tif; the mask goes to <output>/<name>.png."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data import list_pairs, read_pair, to_tensor
from model import DualEfficientNetFPN

STRIDE = 32     # the encoder downsamples by 32, so inputs are padded up to a multiple of it


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder with pre/ and post/")
    ap.add_argument("--output", required=True, help="folder to write <name>.png into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = DualEfficientNetFPN(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list_pairs(args.input)
    for name in names:
        x = to_tensor(*read_pair(args.input, name)).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % STRIDE, 0, -h % STRIDE), mode="reflect")
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)[..., :h, :w]
        mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        Image.fromarray(mask).save(out_dir / f"{name}.png")
    print(f"wrote {len(names)} masks to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
