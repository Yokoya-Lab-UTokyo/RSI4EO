"""Train the starter on the labelled tiles: L1 loss on the scored pixels, one GPU, no tricks."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import TrainCrops
from model import EfficientNetFPN


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/app/data/train")
    ap.add_argument("--out", default="weights/starter.pt")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = EfficientNetFPN().to(device)
    loader = DataLoader(TrainCrops(args.data, args.crop, args.iters * args.batch_size, args.seed),
                        batch_size=args.batch_size, num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.PolynomialLR(optim, total_iters=args.iters, power=0.9)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".train_log.jsonl")
    started = time.time()
    model.train()
    for step, (images, heights, masks) in enumerate(loader, start=1):
        images, heights, masks = (t.to(device, non_blocking=True) for t in (images, heights, masks))
        with torch.autocast(device.type, enabled=amp):
            pred = model(images)
        # Mean absolute error over the scored pixels; a crop without any contributes nothing.
        loss = ((pred.float() - heights).abs() * masks).sum() / masks.sum().clamp_min(1)
        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        sched.step()

        if step % 50 == 0 or step == args.iters:
            entry = {"step": step, "loss": round(loss.item(), 4),
                     "lr": round(sched.get_last_lr()[0], 6),
                     "elapsed_sec": round(time.time() - started, 1)}
            print(json.dumps(entry), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        # Saved along the way, so a run stopped by the 4-hour cap still leaves weights behind.
        if step % args.save_every == 0 or step == args.iters:
            torch.save(model.state_dict(), out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
