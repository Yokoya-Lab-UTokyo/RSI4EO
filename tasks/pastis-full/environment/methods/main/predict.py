"""Write one class-id mask (single-channel 8-bit PNG, 128 x 128, values 0..18) per patch in a folder."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import list_ids, pick_dates, read_series
from model import TemporalMeanFPN


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder of S2_<id>.npy series")
    ap.add_argument("--output", required=True, help="folder to write <id>.png into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--dates", type=int, default=24, help="evenly spaced dates used from each series")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = TemporalMeanFPN(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list_ids(args.input)
    for patch_id in ids:
        x = read_series(args.input, patch_id)
        x = torch.from_numpy(x[pick_dates(len(x), args.dates)]).unsqueeze(0).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        Image.fromarray(mask).save(out_dir / f"{patch_id}.png")
    print(f"wrote {len(ids)} masks to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
