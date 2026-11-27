"""Train the starter StereoNet on the labelled pairs: smooth L1 on all four outputs, one GPU, no tricks."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import LabelledPairs
from model import StereoNet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/app/data/train")
    ap.add_argument("--out", default="weights/starter.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = StereoNet().to(device)
    loader = DataLoader(LabelledPairs(args.data), batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=True)
    total = args.epochs * len(loader)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    torch.backends.cudnn.benchmark = True

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".train_log.jsonl")
    started, step = time.time(), 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        for left, right, disp in loader:
            left, right, disp = (t.to(device, non_blocking=True) for t in (left, right, disp))
            valid = torch.isfinite(disp)
            outs = model(left, right)      # float32 (TF32 convolutions): bfloat16 is too coarse for disparities
            loss = sum(F.smooth_l1_loss(o[valid], disp[valid]) for o in outs) / len(outs)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                entry = {"epoch": epoch, "step": step, "loss": round(loss.item(), 4),
                         "lr": round(sched.get_last_lr()[0], 6), "elapsed_sec": round(time.time() - started, 1)}
                print(json.dumps(entry), flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
        # Saved every epoch, so a run stopped by the 4-hour cap still leaves weights behind.
        torch.save(model.state_dict(), out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
