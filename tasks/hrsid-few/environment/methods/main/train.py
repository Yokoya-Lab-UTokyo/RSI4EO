"""Train the starter on the labelled images: plain Mask R-CNN losses, one GPU, no tricks."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from data import ShipDataset, collate
from model import build_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", default="/app/data/train/images")
    ap.add_argument("--annotations", default="/app/data/train/annotations.json")
    ap.add_argument("--out", default="weights/starter.pt")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = build_model().to(device)
    data = ShipDataset(args.images, args.annotations, args.seed)
    sampler = RandomSampler(data, replacement=True, num_samples=args.iters * args.batch_size)
    loader = DataLoader(data, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    warm = torch.optim.lr_scheduler.LinearLR(optim, start_factor=0.01, total_iters=args.warmup)
    decay = torch.optim.lr_scheduler.PolynomialLR(optim, total_iters=args.iters - args.warmup, power=0.9)
    sched = torch.optim.lr_scheduler.SequentialLR(optim, [warm, decay], milestones=[args.warmup])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".train_log.jsonl")
    started = time.time()
    model.train()
    for step, (images, targets) in enumerate(loader, start=1):
        images = [im.to(device, non_blocking=True) for im in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.autocast(device.type, enabled=amp):
            losses = model(images, targets)
            loss = sum(losses.values())
        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        scaler.step(optim)
        scaler.update()
        sched.step()

        if step % 50 == 0 or step == args.iters:
            entry = {"step": step, "loss": round(loss.item(), 4),
                     **{k: round(v.item(), 4) for k, v in losses.items()},
                     "lr": round(sched.get_last_lr()[0], 6), "elapsed_sec": round(time.time() - started, 1)}
            print(json.dumps(entry), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        # Saved along the way, so a run stopped by the 4-hour cap still leaves weights behind.
        if step % args.save_every == 0 or step == args.iters:
            torch.save(model.state_dict(), out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
