"""Train the starter U-Net on random windows of the training events: MSE on VIL / 255, one GPU, no tricks."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import TrainSegments, list_events
from model import UNet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/app/data/train")
    ap.add_argument("--out", default="weights/starter.pt")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout-last", type=int, default=0,
                    help="leave out the last N events in time (those make_holdout.py --last N uses)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    events = list_events(args.data)
    if args.holdout_last:
        events = events[:-args.holdout_last]
    model = UNet().to(device)
    loader = DataLoader(TrainSegments(args.data, events, args.iters * args.batch_size, args.seed),
                        batch_size=args.batch_size, num_workers=args.workers, drop_last=True,
                        pin_memory=True, persistent_workers=args.workers > 0)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.iters)
    amp = device.type == "cuda"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".train_log.jsonl")
    started = time.time()
    model.train()
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            pred = model(x)
        loss = F.mse_loss(pred.float(), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()

        if step % 100 == 0 or step == args.iters:
            entry = {"step": step, "loss": round(loss.item(), 6), "lr": round(sched.get_last_lr()[0], 7),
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
