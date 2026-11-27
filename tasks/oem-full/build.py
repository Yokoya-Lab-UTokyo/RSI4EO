#!/usr/bin/env python3
"""Build this Harbor task from the official sources.

    python3 build.py --raw <download dir> --out <task dir> [--jobs 8]

The task folder you cloned holds code and text only. This script downloads (or finds in
--raw) everything else and writes a complete, runnable task to --out:

  OpenEarthMap      Zenodo record 7223446, OpenEarthMap.zip (9.1 GB, md5-checked).
                    Downloaded automatically into <raw>/OpenEarthMap.zip.
  xBD               Pre-disaster RGB of the OpenEarthMap tiles that the OpenEarthMap
                    release ships label-only. Needs a free registration at
                    https://xview2.org/dataset ; download the challenge (PNG) release, i.e.
                    train, tier3, test and hold, and extract them so that
                    <raw>/xbd/{train,tier3,test,hold}/images/*_pre_disaster.png exist
                    (or pass --xbd <dir>). The script checks that every file it needs is there.
  Encoders          Hugging Face facebook/dinov3-vitl16-pretrain-sat493m (gated: request access
                    on its model page, then put a read token in the HF_TOKEN environment
                    variable), facebook/dinov2-large, and seven torchvision ImageNet weights
                    from download.pytorch.org. All pinned by revision and checked against
                    environment/checkpoints/SHA256SUMS.
  Reference code    github.com/facebookresearch/dinov3 and .../dinov2 at pinned commits,
                    checked against environment/reference/SHA256SUMS.

The sample lists are in splits/ (one tile name per line):

  train.txt       labelled training tiles      -> environment/data/train/{images,labels}
  unlabeled.txt   unlabelled pool (RGB only)   -> environment/data/unlabeled/images
  val.txt         validation tiles             -> environment/evaluator/val/{images,labels}
                  (self-check service only; never in the agent's image)
  test.txt        hidden test tiles            -> tests/heldout/{images,labels}
                  (grading image only)
  xbd_sources.tsv tile -> xBD file, for the tiles whose RGB comes from xBD

Tiles are copied out of the zip byte for byte. A tile whose RGB comes from xBD is written
as the OpenEarthMap authors do it: the PNG's pixels in a GeoTIFF that takes its
georeferencing from the tile's label file (a tile without a label file becomes a plain
TIFF). Labels are re-encoded as single-channel 8-bit PNG with the pixel values unchanged.
Requires Python 3.9+, numpy, pillow and rasterio.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent

OEM_URL = "https://zenodo.org/api/records/7223446/files/OpenEarthMap.zip/content"
OEM_MD5 = "64155d1dc9d3b68536063f79878e1a67"
OEM_SIZE = 9099481727
OEM_PREFIX = "OpenEarthMap_wo_xBD/"

HF_FILES = [  # (repo, revision, local dir, file, needs the token)
    *[("facebook/dinov3-vitl16-pretrain-sat493m", "f692fa42da72c6797b67cd73494a168d1120d3ee",
       "hf/dinov3-vitl16-pretrain-sat493m", f, True)
      for f in ("config.json", "preprocessor_config.json", "LICENSE.md", "README.md", "model.safetensors")],
    *[("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c", "hf/dinov2-large", f, False)
      for f in ("config.json", "preprocessor_config.json", "README.md", "model.safetensors")],
]
TORCHVISION = ["resnet18-f37072fd", "resnet34-b627a593", "resnet50-0676ba61", "resnet50-11ad3fa6",
               "resnet101-63fe2227", "resnet101-cd907fc2", "efficientnet_b0_rwightman-7f5810bc"]
REFERENCE = [("dinov3", "facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"),
             ("dinov2", "facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8")]

CLASSES = {"0": "unlabelled (ignored when scoring)", "1": "bareland", "2": "rangeland",
           "3": "developed_space", "4": "road", "5": "tree", "6": "water",
           "7": "agriculture_land", "8": "building"}

# Where each split goes: (image dir, label dir or None), relative to the task.
LAYOUT = {
    "train": ("environment/data/train/images", "environment/data/train/labels"),
    "unlabeled": ("environment/data/unlabeled/images", None),
    "val": ("environment/evaluator/val/images", "environment/evaluator/val/labels"),
    "test": ("tests/heldout/images", "tests/heldout/labels"),
}
# The three images that carry /opt/checkpoints and /opt/reference (same bytes in each).
CONTEXTS = ["environment", "environment/evaluator", "tests"]


def log(msg: str) -> None:
    print(msg, flush=True)


# --- downloads ----------------------------------------------------------------------------

class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Hugging Face redirects file downloads to a CDN with a signed URL; do not send the token there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_DropAuthOnRedirect)


def _open(url: str, token: str | None = None, start: int | None = None, end: int | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": "task-build/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if start is not None:
        req.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    return _opener.open(req, timeout=120)


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, token: str | None = None, tries: int = 20) -> None:
    """Download url to dest, resuming a partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            with _open(url, token, start=have if have else None) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:          # server ignored the range: start over
                    f.truncate(0)
                shutil.copyfileobj(r, f, 1 << 22)
            os.replace(part, dest)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416:                          # already complete
                os.replace(part, dest)
                return
            if e.code in (401, 403):
                raise SystemExit(f"{url}: HTTP {e.code}. For the gated DINOv3 repository, request access "
                                 "on its Hugging Face page and set HF_TOKEN to a read token.")
            err = e
        except (urllib.error.URLError, OSError) as e:
            err = e
        log(f"  retry {attempt + 1}/{tries} for {dest.name}: {err}")
        time.sleep(min(60, 5 * (attempt + 1)))
    raise SystemExit(f"could not download {url}")


def fetch_ranges(url: str, dest: Path, size: int, parts: int) -> None:
    """Zenodo throttles each connection, so a large file comes down as byte ranges in parallel."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    chunk = -(-size // parts)
    errors: list[str] = []

    def one(i: int) -> None:
        start, end = i * chunk, min(size, (i + 1) * chunk) - 1
        want, p = end - start + 1, dest.with_name(f"{dest.name}.part{i}")
        for attempt in range(200):
            have = p.stat().st_size if p.exists() else 0
            if have == want:
                return
            if have > want:
                errors.append(f"part {i} is longer than its range")
                return
            try:
                with _open(url, start=start + have, end=end) as r, open(p, "ab") as f:
                    if r.status != 206:
                        errors.append("the server does not support range requests")
                        return
                    shutil.copyfileobj(r, f, 1 << 22)
            except (urllib.error.URLError, OSError):
                time.sleep(5)
        errors.append(f"part {i} gave up")

    threads = [threading.Thread(target=one, args=(i,)) for i in range(parts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit("download failed (re-run to resume): " + "; ".join(errors))
    tmp = dest.with_name(dest.name + ".joined")
    with open(tmp, "wb") as out:
        for i in range(parts):
            with open(dest.with_name(f"{dest.name}.part{i}"), "rb") as f:
                shutil.copyfileobj(f, out, 1 << 22)
    os.replace(tmp, dest)
    for i in range(parts):
        dest.with_name(f"{dest.name}.part{i}").unlink()


def get_oem(raw: Path, parts: int) -> Path:
    z = raw / "OpenEarthMap.zip"
    if z.exists() and z.stat().st_size == OEM_SIZE and _digest(z, "md5") == OEM_MD5:
        log(f"ok (cached)  {z}")
        return z
    log(f"downloading OpenEarthMap (9.1 GB) to {z}")
    fetch_ranges(OEM_URL, z, OEM_SIZE, parts)
    if _digest(z, "md5") != OEM_MD5:
        raise SystemExit(f"{z}: md5 mismatch; delete it and run again")
    log(f"ok           {z}")
    return z


def read_sums(path: Path) -> dict[str, str]:
    sums = {}
    for line in path.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            sums[name.removeprefix("./")] = h
    return sums


def get_checkpoints(raw: Path) -> Path:
    """Download the encoders into <raw>/checkpoints, laid out as /opt/checkpoints."""
    dest = raw / "checkpoints"
    sums = read_sums(HERE / "environment/checkpoints/SHA256SUMS")
    token = os.environ.get("HF_TOKEN", "").strip() or None
    jobs = [(f"https://huggingface.co/{repo}/resolve/{rev}/{f}", f"{sub}/{f}", gated)
            for repo, rev, sub, f, gated in HF_FILES]
    jobs += [(f"https://download.pytorch.org/models/{n}.pth", f"torch/hub/checkpoints/{n}.pth", False)
             for n in TORCHVISION]
    for url, rel, gated in jobs:
        out = dest / rel
        if out.exists() and _digest(out, "sha256") == sums[rel]:
            log(f"ok (cached)  {rel}")
            continue
        if gated and not token:
            raise SystemExit("DINOv3 SAT-493M is a gated model: request access at "
                             "https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m "
                             "and set HF_TOKEN to a read token.")
        out.unlink(missing_ok=True)
        fetch(url, out, token if gated else None)
        if _digest(out, "sha256") != sums[rel]:
            raise SystemExit(f"{rel}: sha256 does not match environment/checkpoints/SHA256SUMS")
        log(f"ok           {rel}")
    return dest


def get_reference(raw: Path) -> Path:
    """Fetch the reference repositories into <raw>/reference, laid out as /opt/reference."""
    dest = raw / "reference"
    sums = {k: v for k, v in read_sums(HERE / "environment/reference/SHA256SUMS").items() if k != "README.md"}
    for name, repo, commit in REFERENCE:
        want = {k: v for k, v in sums.items() if k.startswith(name + "/")}
        have_ok = all((dest / k).is_file() for k in want) and \
            sum(1 for p in (dest / name).rglob("*") if p.is_file()) == len(want) and \
            all(_digest(dest / k, "sha256") == v for k, v in want.items())
        if have_ok:
            log(f"ok (cached)  reference/{name}")
            continue
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            tgz = Path(tmp) / "src.tar.gz"
            fetch(f"https://codeload.github.com/{repo}/tar.gz/{commit}", tgz)
            shutil.rmtree(dest / name, ignore_errors=True)
            (dest / name).mkdir(parents=True)
            with tarfile.open(tgz) as tf:
                for m in tf.getmembers():
                    parts = m.name.split("/", 1)
                    if len(parts) < 2 or not parts[1] or not (m.isfile() or m.isdir()):
                        continue
                    target = dest / name / parts[1]
                    if m.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(m) as src, open(target, "wb") as f:
                            shutil.copyfileobj(src, f)
        got = {str(p.relative_to(dest)).replace(os.sep, "/"): _digest(p, "sha256")
               for p in (dest / name).rglob("*") if p.is_file()}
        if got != want:
            raise SystemExit(f"reference/{name}: files differ from environment/reference/SHA256SUMS")
        log(f"ok           reference/{name}  {repo}@{commit[:12]}")
    return dest


# --- data ---------------------------------------------------------------------------------

def read_splits() -> tuple[dict[str, list[str]], dict[str, str]]:
    splits = {k: [l.strip() for l in (HERE / f"splits/{k}.txt").read_text().splitlines() if l.strip()]
              for k in LAYOUT}
    xbd = {}
    for line in (HERE / "splits/xbd_sources.tsv").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            tile, rel = line.split("\t")
            xbd[tile] = rel
    return splits, xbd


def region_of(tile: str) -> str:
    return tile.rsplit("_", 1)[0]


_zf = None


def _zip(path: str) -> zipfile.ZipFile:
    global _zf
    if _zf is None:
        _zf = zipfile.ZipFile(path)
        _zf.names = set(_zf.namelist())
    return _zf


def write_tile(args: tuple) -> None:
    """Write one tile (and its label) into the task."""
    import numpy as np
    import rasterio
    from PIL import Image

    zip_path, tile, image_dir, label_dir, xbd_png = args
    zf = _zip(zip_path)
    name = tile + ".tif"
    label_member = f"{OEM_PREFIX}{region_of(tile)}/labels/{name}"
    dest = Path(image_dir) / name
    if xbd_png is None:
        dest.write_bytes(zf.read(f"{OEM_PREFIX}{region_of(tile)}/images/{name}"))
    else:
        with Image.open(xbd_png) as im:
            rgb = np.array(im.convert("RGB"))
        if label_member in zf.names:
            with rasterio.MemoryFile(zf.read(label_member)) as mem, mem.open() as src:
                profile = src.profile
            if (profile["height"], profile["width"]) != rgb.shape[:2]:
                raise SystemExit(f"{tile}: xBD image {rgb.shape[:2]} and label "
                                 f"{profile['height'], profile['width']} differ in size")
            # Same layout as the tiles the release ships: 8-bit RGB, pixel-interleaved, uncompressed strips.
            profile.update(count=3, dtype="uint8", photometric="RGB", interleave="pixel", compress=None)
            for key in ("blockxsize", "blockysize", "tiled"):
                profile.pop(key, None)
            with rasterio.open(dest, "w", **profile) as dst:
                for band in range(3):
                    dst.write(rgb[:, :, band], band + 1)
        else:
            Image.fromarray(rgb).save(dest, format="TIFF")
        with Image.open(dest) as check:               # must read back as the same RGB pixels
            if check.mode != "RGB" or not np.array_equal(np.array(check), rgb):
                raise SystemExit(f"{tile}: the written GeoTIFF does not read back as the xBD image")
    if label_dir is not None:
        with Image.open(io.BytesIO(zf.read(label_member))) as im:
            label = np.array(im, dtype=np.uint8)
        if label.ndim != 2 or label.max() > 8:
            raise SystemExit(f"{tile}: unexpected label array {label.shape}")
        out = Path(label_dir) / (tile + ".png")
        Image.fromarray(label).save(out, optimize=True)
        with Image.open(out) as check:                 # the re-encoding must be lossless
            if not np.array_equal(np.array(check, dtype=np.uint8), label):
                raise SystemExit(f"{tile}: PNG round-trip changed the label")


def build_data(out: Path, zip_path: Path, xbd_root: Path, jobs: int) -> None:
    splits, xbd = read_splits()
    missing = [rel for rel in xbd.values() if not (xbd_root / rel).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(xbd)} xBD files are missing under {xbd_root}, e.g. "
                         f"{missing[0]}. Download the xBD challenge release (train, tier3, test, hold) "
                         "from https://xview2.org/dataset and extract it there.")
    work = []
    for split, (image_dir, label_dir) in LAYOUT.items():
        for d in (image_dir, label_dir):
            if d:
                shutil.rmtree(out / d, ignore_errors=True)
                (out / d).mkdir(parents=True)
        for tile in splits[split]:
            src = xbd_root / xbd[tile] if tile in xbd else None
            work.append((str(zip_path), tile, str(out / image_dir), str(out / label_dir) if label_dir else None,
                         str(src) if src else None))
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(write_tile, work, chunksize=16), 1):
            if i % 500 == 0 or i == len(work):
                log(f"  tiles {i}/{len(work)}")
    (out / "environment/data/classes.json").write_text(json.dumps(CLASSES, indent=2) + "\n")
    log("data: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))


def place(src_root: Path, out: Path, sub: str) -> None:
    """Lay <src_root> out as <ctx>/<sub> in each image's build context (hard links where possible)."""
    for ctx in CONTEXTS:
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            target = out / ctx / sub / p.relative_to(src_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            try:
                os.link(p, target)
            except OSError:
                shutil.copy2(p, target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="download directory (kept between runs)")
    ap.add_argument("--out", type=Path, required=True, help="where to write the complete task")
    ap.add_argument("--xbd", type=Path, help="xBD root (default <raw>/xbd)")
    ap.add_argument("--jobs", type=int, default=8, help="parallel workers for writing tiles")
    ap.add_argument("--download-parts", type=int, default=8, help="parallel connections for the Zenodo file")
    args = ap.parse_args()
    raw, out = args.raw.resolve(), args.out.resolve()
    if out == HERE or HERE in out.parents:
        raise SystemExit("--out must be outside this folder")
    raw.mkdir(parents=True, exist_ok=True)

    zip_path = get_oem(raw, args.download_parts)
    ckpt = get_checkpoints(raw)
    ref = get_reference(raw)

    # Code and text of the task, then data, checkpoints and reference code into it.
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HERE, out, ignore=lambda d, names: [n for n in names if n == "__pycache__" or
                                                        (Path(d) == HERE and n in ("build.py", "splits"))])
    build_data(out, zip_path, (args.xbd or raw / "xbd").resolve(), args.jobs)
    place(ckpt, out, "checkpoints")   # next to the README.md and SHA256SUMS that ship with the task
    place(ref, out, "reference")
    for f in ("environment/methods/main/run.sh", "environment/methods/main/train.sh",
              "environment/tools/selfcheck", "tests/test.sh", "solution/solve.sh"):
        os.chmod(out / f, 0o755)
    rc = os.system(f'"{sys.executable}" "{out / "check_common.py"}" "{out}"')
    if rc != 0:
        raise SystemExit("check_common.py failed")
    log(f"done: {out}\n  harbor run -p {out} -a oracle")


if __name__ == "__main__":
    main()
