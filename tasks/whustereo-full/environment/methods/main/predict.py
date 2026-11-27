"""Write one disparity map (single-band float32 TIFF, 1024 x 1024) per pair in a set directory."""

import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch

from data import read_image
from model import StereoNet


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder with left/ and right/ (the grader's <input_dir>)")
    ap.add_argument("--output", required=True, help="folder to write <id>.tif into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = StereoNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    # <input_dir> is laid out like /app/data/train/inputs: left/<id>.tif and right/<id>.tif.
    root = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (root / "left").glob("*.tif"))
    for pair_id in ids:
        left = read_image(str(root / "left" / f"{pair_id}.tif"))
        right = read_image(str(root / "right" / f"{pair_id}.tif"))
        l = torch.from_numpy(left)[None, None].to(device)
        r = torch.from_numpy(right)[None, None].to(device)
        disp = model(l, r)[-1]
        tifffile.imwrite(out_dir / f"{pair_id}.tif", disp[0, 0].cpu().numpy().astype(np.float32))
    print(f"wrote {len(ids)} disparity maps to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
