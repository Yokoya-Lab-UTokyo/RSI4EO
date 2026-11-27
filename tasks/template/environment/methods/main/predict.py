"""Write one class-id mask (single-channel 8-bit PNG, the input's size) per tile in a folder."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data import list_ids, read_image
from model import EfficientFPN


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder of <id>.png tiles")
    ap.add_argument("--output", required=True, help="folder to write <id>.png into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = EfficientFPN(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list_ids(args.input)
    for tile_id in ids:
        x = torch.from_numpy(read_image(args.input, tile_id)).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        pad_h, pad_w = (-h) % 32, (-w) % 32                 # the encoder's stride
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)[..., :h, :w]
        mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        Image.fromarray(mask).save(out_dir / f"{tile_id}.png")
    print(f"wrote {len(ids)} masks to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
