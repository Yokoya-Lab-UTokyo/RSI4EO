#!/usr/bin/env python3
"""Build the `sevir-full` Harbor task from the public SEVIR release (VIL only).

    python build.py --raw <SEVIR dir> --out <task dir> [--download] [--workers N]

<SEVIR dir> holds CATALOG.csv and data/vil/<year>/SEVIR_VIL_*.h5 as in the public bucket
s3://sevir (https://registry.opendata.aws/sevir/). With --download the missing files are
fetched over HTTPS from that bucket (14 files, about 168 GB; no account needed).
<task dir> is created (it must not exist). The sets are too large to copy into images
(about 86, 33 and 45 GB), so they go to <task dir>/mounts/sevir/ and the compose files bind them
read-only into the containers:

  mounts/sevir/train/events/e<nnnnn>.npy     uint8 (49, 384, 384): every training event in full
  mounts/sevir/train/events.csv              event, start_utc, event_type, center_lat, center_lon
  mounts/sevir/val/{inputs,labels}/v<nnnnn>.npy      (13, 384, 384) in, (12, 384, 384) out
  mounts/sevir/heldout/{inputs,labels}/t<nnnnn>.npy

The split is Earthformer's (VIL rows without missing data; train up to 2019-01-01, validation
up to 2019-06-01, test after; ids with more than one VIL row dropped; three 25-frame samples per
event with stride 12). Which event and segment each id is comes from splits/. Needs numpy and h5py.
"""
import argparse
import csv
import datetime as dt
import os
import shutil
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = "${RSI4EO_MOUNTS:?run build.py first}"
BUCKET = "https://sevir.s3.amazonaws.com/"
SEQ, N_IN, RAW_LEN = 25, 13, 49
FILES = {  # file under data/ -> size in bytes
    "vil/2017/SEVIR_VIL_RANDOMEVENTS_2017_0501_0831.h5": 10404525376,
    "vil/2017/SEVIR_VIL_RANDOMEVENTS_2017_0901_1231.h5": 13728191896,
    "vil/2017/SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5": 1394497418,
    "vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5": 4949371586,
    "vil/2018/SEVIR_VIL_RANDOMEVENTS_2018_0101_0430.h5": 12369823840,
    "vil/2018/SEVIR_VIL_RANDOMEVENTS_2018_0501_0831.h5": 17109661312,
    "vil/2018/SEVIR_VIL_RANDOMEVENTS_2018_0901_1231.h5": 16213716424,
    "vil/2018/SEVIR_VIL_STORMEVENTS_2018_0101_0630.h5": 5729709818,
    "vil/2018/SEVIR_VIL_STORMEVENTS_2018_0701_1231.h5": 6119878934,
    "vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0101_0430.h5": 16300420768,
    "vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0501_0831.h5": 16791745384,
    "vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0901_1231.h5": 16177589614,
    "vil/2019/SEVIR_VIL_STORMEVENTS_2019_0101_0630.h5": 6148780350,
    "vil/2019/SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5": 3908920610,
}


def fetch(url: str, dest: Path, size: int | None = None) -> None:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if have else "wb") as f:
        shutil.copyfileobj(r, f, 1 << 24)
    if size is not None and tmp.stat().st_size != size:
        sys.exit(f"{url}: got {tmp.stat().st_size} bytes, expected {size}; run again to resume")
    os.replace(tmp, dest)


def read_split(name: str) -> list[list[str]]:
    lines = (HERE / "splits" / f"{name}.txt").read_text().splitlines()
    return [l.split("\t") for l in lines if l and not l.startswith("#")]


def copy_skeleton(out: Path) -> None:
    for item in ("task.toml", "instruction.md", "SELECTION.txt", "environment", "tests", "solution"):
        src = HERE / item
        if src.is_dir():
            shutil.copytree(src, out / item, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif src.exists():
            shutil.copy2(src, out / item)


def fill_compose(out: Path) -> None:
    mounts = str((out / "mounts").resolve())
    for p in (out / "environment/docker-compose.yaml", out / "tests/docker-compose.yaml"):
        p.write_text(p.read_text().replace(TOKEN, mounts))


def parse_time(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.strip().replace("Z", ""))


def catalog(raw: Path) -> dict[str, dict]:
    """VIL rows without missing data, by SEVIR id (ids with more than one such row are left out)."""
    rows = defaultdict(list)
    with open(raw / "CATALOG.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["img_type"] == "vil" and float(r["pct_missing"]) == 0:
                rows[r["id"]].append(r)
    return {k: v[0] for k, v in rows.items() if len(v) == 1}


def convert(job):
    """One HDF5 file: write every event and segment of it that the task uses."""
    import h5py
    import numpy as np
    path, tasks = job
    with h5py.File(path, "r") as h:
        vil = h["vil"]
        for index, outputs in tasks:
            ev = np.ascontiguousarray(np.transpose(vil[index], (2, 0, 1)))      # (49, 384, 384) uint8
            assert ev.shape == (RAW_LEN, 384, 384) and ev.dtype == np.uint8, (path, index, ev.shape, ev.dtype)
            for kind, dest, start in outputs:
                if kind == "event":
                    arrays = [(dest, ev)]
                else:
                    seg = ev[start:start + SEQ]
                    arrays = [(dest[0], seg[:N_IN]), (dest[1], seg[N_IN:])]
                for d, a in arrays:
                    tmp = d + ".tmp.npy"
                    np.save(tmp, np.ascontiguousarray(a))
                    os.replace(tmp, d)
    return path, len(tasks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="directory with CATALOG.csv and data/vil/")
    ap.add_argument("--out", required=True, type=Path, help="task directory to create")
    ap.add_argument("--download", action="store_true", help="fetch missing SEVIR files from the public bucket")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--files", nargs="+", metavar="NAME",
                    help="convert only these HDF5 files (base names): a partial build, for a quick check")
    args = ap.parse_args()
    wanted = {rel for rel in FILES if args.files is None or os.path.basename(rel) in args.files}
    if args.download:
        fetch(BUCKET + "CATALOG.csv", args.raw / "CATALOG.csv")
        for rel, size in FILES.items():
            fetch(BUCKET + "data/" + rel, args.raw / "data" / rel, size)
    bad = [rel for rel, size in FILES.items() if rel in wanted and not (args.raw / "data" / rel).is_file()
           or (args.raw / "data" / rel).stat().st_size != size]
    if not (args.raw / "CATALOG.csv").is_file() or bad:
        sys.exit(f"CATALOG.csv or {len(bad)} HDF5 files missing or incomplete under {args.raw} (e.g. {bad[:2]}); use --download")
    if args.out.exists():
        sys.exit(f"{args.out} exists already")
    os.umask(0o022)
    args.out.mkdir(parents=True)
    copy_skeleton(args.out)
    fill_compose(args.out)
    o = args.out / "mounts/sevir"
    for d in ("train/events", "val/inputs", "val/labels", "heldout/inputs", "heldout/labels"):
        (o / d).mkdir(parents=True)

    cat = catalog(args.raw)
    jobs = defaultdict(list)                     # HDF5 file -> [(index, outputs)]
    with open(o / "train/events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event", "start_utc", "event_type", "center_lat", "center_lon"])
        for eid, sid, fname, findex in read_split("labelled"):
            r = cat[sid]
            assert (r["file_name"], r["file_index"]) == (fname, findex), sid
            start = parse_time(r["time_utc"]) + dt.timedelta(minutes=int(r["minute_offsets"].split(":")[0]))
            lat = (float(r["llcrnrlat"]) + float(r["urcrnrlat"])) / 2
            lon = (float(r["llcrnrlon"]) + float(r["urcrnrlon"])) / 2
            w.writerow([eid, start.strftime("%Y-%m-%dT%H:%M:%SZ"), "storm" if sid.startswith("S") else "random",
                        f"{lat:.3f}", f"{lon:.3f}"])
            jobs[fname].append((int(findex), [("event", str(o / "train/events" / f"{eid}.npy"), 0)]))
    for split, sub in (("val", "val"), ("test", "heldout")):
        per_event = defaultdict(list)
        for sample, sid, start, fname, findex in read_split(split):
            assert (cat[sid]["file_name"], cat[sid]["file_index"]) == (fname, findex), sid
            per_event[(fname, int(findex))].append(
                ("segment", (str(o / sub / "inputs" / f"{sample}.npy"), str(o / sub / "labels" / f"{sample}.npy")), int(start)))
        for (fname, idx), outs in per_event.items():
            jobs[fname].append((idx, outs))
    todo = [(str(args.raw / "data" / fn), sorted(t)) for fn, t in sorted(jobs.items()) if fn in wanted]
    with ProcessPoolExecutor(args.workers) as ex:
        for path, n in ex.map(convert, todo):
            print(f"  {os.path.basename(path)}: {n} events", flush=True)
    for sub in ("val/labels", "heldout/labels"):
        os.chmod(o / sub, 0o700)
    for p in ("environment/methods/main/run.sh", "environment/methods/main/train.sh", "environment/tools/selfcheck",
              "tests/test.sh", "solution/solve.sh"):
        os.chmod(args.out / p, 0o755)
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
