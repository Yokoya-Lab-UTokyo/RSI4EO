#!/usr/bin/env python3
"""Build this task package: the HRSID data, the detection wheels, the pretrained checkpoints
and the reference code.

    HF_TOKEN=<token> python3 build.py --raw <dir> [--download] [--out <package dir>]

--raw    a directory with HRSID_jpg.zip, the JPG release of HRSID from the authors' Google
         Drive (linked from github.com/chaozhong2010/HRSID). With --download it is fetched
         there first (Google Drive may refuse scripted downloads; then download it by hand).
--out    the package directory to fill (default: the directory of this script).
HF_TOKEN a Hugging Face token whose account has been granted access to the gated
         facebook/dinov3-vitl16-pretrain-sat493m repository (see README.md).

Everything is checked against pinned hashes: the archive against its sha256, the wheels
against environment/wheels/SHA256SUMS, the checkpoints against
environment/checkpoints/SHA256SUMS, the reference code against environment/reference/SHA256SUMS.
Images are copied out of the archive byte for byte. The annotation files are subsets of the
official COCO files. Validation and test images get the names listed in splits/val.txt and
splits/test.txt (an official name gives the scene and pixel window, and the official test
split shares scenes with the training split). Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VARIANT = "full"          # "few": 36 annotated images + unlabelled pool; "full": all pool images annotated
PKG_DEFAULT = Path(__file__).resolve().parent
CONTEXTS = ["environment", "environment/evaluator", "tests"]

# --- data ------------------------------------------------------------------------------
ARCHIVE = "HRSID_jpg.zip"
ARCHIVE_SHA256 = "f42117babc7be3699e65848368a53dfbb9fd0d64dd5353f22f68c530d3713071"
ARCHIVE_DRIVE_ID = "1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms"
PREFIX = "HRSID_JPG/"
SPLIT_SIZES = {"few": {"train": 36, "unlabeled": 3054, "val": 552, "test": 1962},
               "full": {"train": 3090, "val": 552, "test": 1962}}
DATA_DIRS = ["environment/data", "environment/evaluator/val", "tests/heldout"]

# --- detection wheels (Astral's prebuilt cu130 builds; content-addressed URLs) -------------
WHEEL_BASE = "https://wheels.astral.sh/artifacts"

# --- pretrained checkpoints (paths under checkpoints/) ------------------------------------
DINOV3 = ("facebook/dinov3-vitl16-pretrain-sat493m", "f692fa42da72c6797b67cd73494a168d1120d3ee")
DINOV2 = ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c")
TORCHVISION = ["resnet18-f37072fd", "resnet34-b627a593", "resnet50-0676ba61", "resnet50-11ad3fa6",
               "resnet101-63fe2227", "resnet101-cd907fc2", "efficientnet_b0_rwightman-7f5810bc"]
CHECKPOINTS = (
    [(f"hf/dinov3-vitl16-pretrain-sat493m/{f}", f"https://huggingface.co/{DINOV3[0]}/resolve/{DINOV3[1]}/{f}", True)
     for f in ("config.json", "preprocessor_config.json", "LICENSE.md", "README.md", "model.safetensors")]
    + [(f"hf/dinov2-large/{f}", f"https://huggingface.co/{DINOV2[0]}/resolve/{DINOV2[1]}/{f}", False)
       for f in ("config.json", "preprocessor_config.json", "README.md", "model.safetensors")]
    + [(f"torch/hub/checkpoints/{f}.pth", f"https://download.pytorch.org/models/{f}.pth", False) for f in TORCHVISION]
)

# --- reference source code (directories under reference/): regular files only -------------
REFERENCE = [
    ("dinov3", "facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"),
    ("dinov2", "facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
    ("detectron2", "facebookresearch/detectron2", "02b5c4e295e990042a714712c21dc79b731e8833"),
    ("mmdetection", "open-mmlab/mmdetection", "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a"),
]


def log(*a):
    print(*a, flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_sums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        digest, rel = line.split("  ", 1)
        out[rel[2:] if rel.startswith("./") else rel] = digest
    return out


def download(url: str, dest: Path, token: str | None = None):
    """Download url to dest, resuming a partial dest.part."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "task-build/1"})
    if token:                              # not forwarded to the storage host a download redirects to
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req) as r:
        if have and r.status != 206:
            have = 0
        with open(part, "ab" if have else "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
    os.replace(part, dest)


def write_atomic(dest: Path, data: bytes):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# --------------------------------------------------------------------------------- data
def read_names(pkg: Path, part: str) -> list[str]:
    f = pkg / "splits" / f"{part}.txt"
    return [l.strip() for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def read_map(pkg: Path, part: str) -> dict[str, str]:
    """splits/<part>.txt: '<official file name> <file name in the package>' per line."""
    return dict(l.split() for l in read_names(pkg, part))


def coco_subset(coco: dict, names: list[str]) -> dict:
    keep = set(names)
    images = [im for im in coco["images"] if im["file_name"] in keep]
    if len(images) != len(keep):
        raise SystemExit("an image of splits/ is missing from the official annotations")
    ids = {im["id"] for im in images}
    return {"info": {"description": "HRSID (Wei et al., IEEE Access 2020), subset", "year": 2020},
            "licenses": [], "categories": coco["categories"], "images": images,
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}


def renamed(coco: dict, names: dict[str, str]) -> dict:
    coco = copy.deepcopy(coco)
    for im in coco["images"]:
        im["file_name"] = names[im["file_name"]]
    return coco


def build_data(pkg: Path, raw: Path, fetch: bool, force: bool):
    z = raw / ARCHIVE
    if not z.exists():
        if not fetch:
            raise SystemExit(f"{z} not found: download HRSID_jpg.zip (the JPG release linked from "
                             "https://github.com/chaozhong2010/HRSID) or pass --download")
        log(f"downloading {ARCHIVE} from Google Drive")
        download(f"https://drive.usercontent.google.com/download?id={ARCHIVE_DRIVE_ID}&export=download&confirm=t", z)
    log(f"checking {ARCHIVE}")
    if sha256(z) != ARCHIVE_SHA256:
        raise SystemExit(f"{z}: sha256 differs from the HRSID JPG release this task was made from")

    train, unlabeled = read_names(pkg, "train"), read_names(pkg, "unlabeled")
    val, test = read_map(pkg, "val"), read_map(pkg, "test")
    sizes = {k: len(v) for k, v in (("train", train), ("unlabeled", unlabeled), ("val", val), ("test", test)) if v}
    if sizes != SPLIT_SIZES[VARIANT]:
        raise SystemExit(f"splits/ does not match the {VARIANT} variant: {sizes}")
    official = train + unlabeled + list(val) + list(test)
    hidden = list(val.values()) + list(test.values())
    if len(official) != len(set(official)) or len(hidden) != len(set(hidden)):
        raise SystemExit("a name appears twice in splits/")

    for d in DATA_DIRS:
        if (pkg / d).exists() and any((pkg / d).iterdir()):
            if not force:
                raise SystemExit(f"{pkg / d} is not empty; pass --force to rebuild the data")
            shutil.rmtree(pkg / d)
    with zipfile.ZipFile(z) as zf:
        coco_train = json.loads(zf.read(PREFIX + "annotations/train2017.json"))
        coco_test = json.loads(zf.read(PREFIX + "annotations/test2017.json"))

        def put(name: str, dest: Path):
            write_atomic(dest, zf.read(PREFIX + "JPEGImages/" + name))

        for f in train:
            put(f, pkg / "environment/data/train/images" / f)
        write_atomic(pkg / "environment/data/train/annotations.json",
                     json.dumps(coco_subset(coco_train, train)).encode())
        for f in unlabeled:
            put(f, pkg / "environment/data/unlabeled/images" / f)
        for f, h in val.items():
            put(f, pkg / "environment/evaluator/val/images" / h)
        write_atomic(pkg / "environment/evaluator/val/labels/annotations.json",
                     json.dumps(renamed(coco_subset(coco_train, list(val)), val)).encode())
        for f, h in test.items():
            put(f, pkg / "tests/heldout/images" / h)
        write_atomic(pkg / "tests/heldout/labels/annotations.json",
                     json.dumps(renamed(coco_subset(coco_test, list(test)), test)).encode())
    log(f"data: {len(train)} annotated, {len(unlabeled)} unlabelled, {len(val)} validation, {len(test)} test images")


# ------------------------------------------------------------------------------- wheels
def build_wheels(pkg: Path):
    first = pkg / CONTEXTS[0] / "wheels"
    want = read_sums(first / "SHA256SUMS")
    for name, digest in want.items():
        dest = first / name
        if dest.exists() and sha256(dest) == digest:
            log(f"ok (present) {name}")
            continue
        log(f"downloading {name}")
        download(f"{WHEEL_BASE}/{digest}/{name}", dest)
        if sha256(dest) != digest:
            raise SystemExit(f"{name}: sha256 differs from wheels/SHA256SUMS")
    for c in CONTEXTS[1:]:
        for name in want:
            link_or_copy(first / name, pkg / c / "wheels" / name)


# -------------------------------------------------------------------------- checkpoints
def build_checkpoints(pkg: Path):
    first = pkg / CONTEXTS[0] / "checkpoints"
    want = read_sums(first / "SHA256SUMS")
    token = os.environ.get("HF_TOKEN")
    if {rel for rel, _u, _g in CHECKPOINTS} | {"README.md"} != set(want):
        raise SystemExit("the checkpoint list and checkpoints/SHA256SUMS disagree")
    for rel, url, gated in CHECKPOINTS:
        dest = first / rel
        if dest.exists() and sha256(dest) == want[rel]:
            log(f"ok (present) {rel}")
            continue
        if gated and not token:
            raise SystemExit(f"{rel}: set HF_TOKEN to a token with access to {DINOV3[0]} (see README.md)")
        log(f"downloading {rel}")
        download(url, dest, token if url.startswith("https://huggingface.co/") else None)
        if sha256(dest) != want[rel]:
            raise SystemExit(f"{rel}: sha256 differs from checkpoints/SHA256SUMS")
    for c in CONTEXTS[1:]:
        for rel, _u, _g in CHECKPOINTS:
            link_or_copy(first / rel, pkg / c / "checkpoints" / rel)


# ---------------------------------------------------------------------------- reference
def build_reference(pkg: Path):
    first = pkg / CONTEXTS[0] / "reference"
    want = read_sums(first / "SHA256SUMS")
    for d, repo, commit in REFERENCE:
        log(f"downloading {repo}@{commit[:7]}")
        url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "task-build/1"})) as r:
            data = r.read()
        dest = first / d
        if dest.exists():
            shutil.rmtree(dest)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for m in tar.getmembers():
                if not m.isfile():                 # directories, and symbolic links (not shipped)
                    continue
                parts = Path(m.name).parts[1:]     # drop <repo>-<commit>/
                if not parts or ".." in parts:
                    raise SystemExit(f"refusing archive member {m.name!r}")
                write_atomic(dest.joinpath(*parts), tar.extractfile(m).read())
    have = {p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    bad = sorted(set(want) ^ have) + sorted(r for r in set(want) & have if sha256(first / r) != want[r])
    if bad:
        raise SystemExit(f"reference code differs from reference/SHA256SUMS: {bad[:10]}")
    for c in CONTEXTS[1:]:
        for d, *_ in REFERENCE:
            dest = pkg / c / "reference" / d
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(first / d, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="directory with HRSID_jpg.zip")
    ap.add_argument("--download", action="store_true", help="download HRSID_jpg.zip into --raw if missing")
    ap.add_argument("--out", type=Path, default=PKG_DEFAULT, help="package directory (default: this one)")
    ap.add_argument("--force", action="store_true", help="replace data already built")
    ap.add_argument("--skip", nargs="*", default=[], choices=["data", "wheels", "checkpoints", "reference"])
    a = ap.parse_args()
    pkg = a.out.resolve()
    if not (pkg / "task.toml").is_file() or not (pkg / "splits").is_dir():
        raise SystemExit(f"{pkg} is not this task package")
    if "data" not in a.skip:
        build_data(pkg, a.raw.resolve(), a.download, a.force)
    if "wheels" not in a.skip:
        build_wheels(pkg)
    if "checkpoints" not in a.skip:
        build_checkpoints(pkg)
    if "reference" not in a.skip:
        build_reference(pkg)
    rc = subprocess.run([sys.executable, str(pkg / "check_common.py"), "--built"]).returncode
    if rc:
        raise SystemExit("check_common.py failed")
    log(f"{pkg}: built ({VARIANT})")


if __name__ == "__main__":
    main()
