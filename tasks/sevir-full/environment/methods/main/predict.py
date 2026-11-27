"""Write one 12-frame forecast (uint8 .npy, (12, 384, 384), VIL levels 0-255) per input sequence in a folder."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import InputSamples
from model import UNet


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder of <id>.npy input sequences")
    ap.add_argument("--output", required=True, help="folder to write <id>.npy forecasts into")
    ap.add_argument("--weights", default="weights/starter.pt")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = UNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = InputSamples(args.input)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers)
    for ids, x in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            y = model(x.to(device, non_blocking=True))
        y = (y.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        for sample_id, forecast in zip(ids, y):
            np.save(out_dir / f"{sample_id}.npy", forecast)
    print(f"wrote {len(data)} forecasts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
