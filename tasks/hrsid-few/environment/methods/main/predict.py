"""Write one prediction file per image: <stem>.json with the ship instances (score + RLE mask)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils

from data import list_images, read_image, to_tensor
from model import build_model

SCORE_THRESHOLD = 0.05      # COCO AP rewards keeping low-scoring detections
MASK_THRESHOLD = 0.5


def encode(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder of images")
    ap.add_argument("--output", required=True, help="folder to write <image stem>.json into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.roi_heads.score_thresh = SCORE_THRESHOLD
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_images(args.input)
    for i in range(0, len(paths), args.batch_size):
        chunk = paths[i:i + args.batch_size]
        images = [to_tensor(read_image(p)).to(device) for p in chunk]
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            results = model(images)
        for path, res in zip(chunk, results):
            masks = (res["masks"][:, 0] > MASK_THRESHOLD).cpu().numpy()
            scores = res["scores"].float().cpu().tolist()
            inst = [{"score": round(min(max(s, 0.0), 1.0), 6), "rle": encode(m)}
                    for s, m in zip(scores, masks) if m.any()]
            (out_dir / f"{path.stem}.json").write_text(json.dumps({"instances": inst}))
    print(f"wrote {len(paths)} prediction files to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
