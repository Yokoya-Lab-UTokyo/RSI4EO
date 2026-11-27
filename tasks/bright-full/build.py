#!/usr/bin/env python3
"""Build this task package: the BRIGHT data, the pretrained checkpoints and the reference code.

    HF_TOKEN=<token> python3 build.py --raw <dir> [--download] [--out <package dir>]

--raw    a directory with the three BRIGHT archives from the Hugging Face dataset
         Kullervo/BRIGHT (pre-event.zip, post-event.zip, target.zip). With --download they
         are fetched there first, at the pinned revision.
--out    the package directory to fill (default: the directory of this script).
HF_TOKEN a Hugging Face token whose account has been granted access to the gated
         facebook/dinov3-vitl16-pretrain-sat493m repository (see README.md).

Everything is checked against pinned hashes: the archives against their Hugging Face LFS
sha256, the checkpoints against environment/checkpoints/SHA256SUMS, the reference code
against environment/reference/SHA256SUMS. Each image file is copied out of the archives
byte for byte; nothing is re-encoded. Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VARIANT = "full"          # "few": 14 labelled pairs + unlabelled pool; "full": all training pairs labelled
PKG_DEFAULT = Path(__file__).resolve().parent
CONTEXTS = ["environment", "environment/evaluator", "tests"]

# --- data ------------------------------------------------------------------------------
BRIGHT_REPO, BRIGHT_REV = "Kullervo/BRIGHT", "46f202d9520cb0844a6ca4679d016d0d27a6d58c"
ARCHIVES = {   # name: (LFS sha256, member directory, member suffix, kind)
    "pre-event.zip": ("8e737a470e268ea3443b3cf715acca5973a0b3b858fd506b2eb9789fd15499f2", "pre-event", "_pre_disaster.tif", "pre"),
    "post-event.zip": ("1618cab29e135ce4ea515abf1a1a1808af2aca17c133cfdbffa5aaa35cfb6697", "post-event", "_post_disaster.tif", "post"),
    "target.zip": ("a9f568d0be6a70cfb9f28bc84c15189965c45eb91fb21c121050d5dd86638e3e", "target", "_building_damage.tif", "labels"),
}
# Where each split goes, per file kind (pre-event optical, post-event SAR, label).
LAYOUT = {
    "train": {"pre": "environment/data/train/pre", "post": "environment/data/train/post",
              "labels": "environment/data/train/labels"},
    "unlabeled": {"pre": "environment/data/unlabeled/pre", "post": "environment/data/unlabeled/post"},
    "val": {"pre": "environment/evaluator/val/images/pre", "post": "environment/evaluator/val/images/post",
            "labels": "environment/evaluator/val/labels"},
    "test": {"pre": "tests/heldout/images/pre", "post": "tests/heldout/images/post", "labels": "tests/heldout/labels"},
}
SPLIT_SIZES = {"few": {"train": 14, "unlabeled": 2904, "val": 450, "test": 878},
               "full": {"train": 2918, "val": 450, "test": 878}}
DATA_DIRS = ["environment/data", "environment/evaluator/val", "tests/heldout"]

# --- pretrained checkpoints (paths under checkpoints/) ------------------------------------
DINOV3 = ("facebook/dinov3-vitl16-pretrain-sat493m", "f692fa42da72c6797b67cd73494a168d1120d3ee")
DINOV2 = ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c")
TORCHVISION = ["resnet18-f37072fd", "resnet34-b627a593", "resnet50-0676ba61", "resnet50-11ad3fa6",
               "resnet101-63fe2227", "resnet101-cd907fc2", "efficientnet_b0_rwightman-7f5810bc", "swin_t-704ceda3"]
CHECKPOINTS = (
    [(f"hf/dinov3-vitl16-pretrain-sat493m/{f}", f"https://huggingface.co/{DINOV3[0]}/resolve/{DINOV3[1]}/{f}", True)
     for f in ("config.json", "preprocessor_config.json", "LICENSE.md", "README.md", "model.safetensors")]
    + [(f"hf/dinov2-large/{f}", f"https://huggingface.co/{DINOV2[0]}/resolve/{DINOV2[1]}/{f}", False)
       for f in ("config.json", "preprocessor_config.json", "README.md", "model.safetensors")]
    + [(f"torch/hub/checkpoints/{f}.pth", f"https://download.pytorch.org/models/{f}.pth", False) for f in TORCHVISION]
    + [("vmamba/vssm_tiny_0230_ckpt_epoch_262.pth",
        "https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm_tiny_0230_ckpt_epoch_262.pth", False)]
)

# --- reference source code (directories under reference/) --------------------------------
# (directory, GitHub repository, commit, paths removed: lists of the validation and test pairs,
#  figures, and parts about other tasks)
REFERENCE = [
    ("dinov3", "facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751", []),
    ("dinov2", "facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8", []),
    ("bright", "ChenHongruixuan/BRIGHT", "59269142f3a3550320513e362692732f46486985",
     ["figure", "bda_benchmark/dataset/splitname", "dfc25_legacy/dataset/splitname", "cvprw26",
      "umim_benchmark", "umcd_benchmark", "bda_benchmark/README_DFC25.md"]),
    ("ChangeMamba", "ChenHongruixuan/ChangeMamba", "9ce9cec13f9ea14bc0ad91f071577ec9b3a97983",
     ["figures", "changedetection/datasets/data_name_list/BRIGHT"]),
    ("torchange", "Z-Zheng/pytorch-change-models", "190b07a2eb4c389a5dc3f72802c67f428cdfd6b7", []),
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
            have = 0                       # server ignored the range: start over
        with open(part, "ab" if have else "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
    os.replace(part, dest)


def write_atomic(dest: Path, data: bytes):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


# --------------------------------------------------------------------------------- data
def read_split(pkg: Path, part: str) -> list[str]:
    f = pkg / "splits" / f"{part}.txt"
    return [l.strip() for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def build_data(pkg: Path, raw: Path, fetch: bool, force: bool):
    for name, (digest, *_rest) in ARCHIVES.items():
        p = raw / name
        if not p.exists():
            if not fetch:
                raise SystemExit(f"{p} not found: download it from https://huggingface.co/datasets/{BRIGHT_REPO} "
                                 f"(revision {BRIGHT_REV}) or pass --download")
            log(f"downloading {name}")
            download(f"https://huggingface.co/datasets/{BRIGHT_REPO}/resolve/{BRIGHT_REV}/{name}", p,
                     os.environ.get("HF_TOKEN"))
        log(f"checking {name}")
        if sha256(p) != digest:
            raise SystemExit(f"{p}: sha256 differs from revision {BRIGHT_REV} of {BRIGHT_REPO}")

    splits = {part: read_split(pkg, part) for part in LAYOUT}
    sizes = {k: len(v) for k, v in splits.items() if v}
    if sizes != SPLIT_SIZES[VARIANT]:
        raise SystemExit(f"splits/ does not match the {VARIANT} variant: {sizes}")
    names = [n for v in splits.values() for n in v]
    if len(names) != len(set(names)):
        raise SystemExit("a pair appears in two splits")

    for d in DATA_DIRS:
        if (pkg / d).exists() and any((pkg / d).iterdir()):
            if not force:
                raise SystemExit(f"{pkg / d} is not empty; pass --force to rebuild the data")
            shutil.rmtree(pkg / d)
    for name, (_digest, folder, suffix, kind) in ARCHIVES.items():
        with zipfile.ZipFile(raw / name) as zf:
            members = set(zf.namelist())
            n = 0
            for part, pairs in splits.items():
                if kind not in LAYOUT[part]:
                    continue
                for pair in pairs:
                    m = f"{folder}/{pair}{suffix}"
                    if m not in members:
                        raise SystemExit(f"{name}: no member {m}")
                    write_atomic(pkg / LAYOUT[part][kind] / f"{pair}.tif", zf.read(m))
                    n += 1
            log(f"{name}: {n} files")
    write_atomic(pkg / "environment/data/classes.json", (pkg / "splits/classes.json").read_bytes())


# -------------------------------------------------------------------------- checkpoints
def build_checkpoints(pkg: Path):
    first = pkg / CONTEXTS[0] / "checkpoints"
    want = read_sums(first / "SHA256SUMS")
    token = os.environ.get("HF_TOKEN")
    listed = {rel for rel, _url, _gated in CHECKPOINTS} | {"README.md"}
    if listed != set(want):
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
        for rel, _url, _gated in CHECKPOINTS:
            link_or_copy(first / rel, pkg / c / "checkpoints" / rel)


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ---------------------------------------------------------------------------- reference
def safe_extract(tar: tarfile.TarFile, dest: Path):
    for m in tar.getmembers():
        p = Path(m.name)
        if p.is_absolute() or ".." in p.parts or m.isdev():
            raise SystemExit(f"refusing archive member {m.name!r}")
        if (m.issym() or m.islnk()) and (Path(m.linkname).is_absolute() or ".." in Path(m.linkname).parts):
            raise SystemExit(f"refusing link {m.name!r} -> {m.linkname!r}")
    tar.extractall(dest)


def build_reference(pkg: Path):
    first = pkg / CONTEXTS[0] / "reference"
    want = read_sums(first / "SHA256SUMS")
    with tempfile.TemporaryDirectory() as tmp:
        for d, repo, commit, drop in REFERENCE:
            log(f"downloading {repo}@{commit[:7]}")
            url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "task-build/1"})) as r:
                data = r.read()
            x = Path(tmp) / d
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                safe_extract(tar, x)
            (top,) = list(x.iterdir())             # <repo>-<commit>/
            for rel in drop:
                p = top / rel
                if not p.exists():
                    raise SystemExit(f"{repo}: nothing at {rel} to remove")
                shutil.rmtree(p) if p.is_dir() else p.unlink()
            dest = first / d
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(top, dest, symlinks=True)
    have = {p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    bad = sorted(set(want) ^ have) + sorted(r for r in set(want) & have if sha256(first / r) != want[r])
    if bad:
        raise SystemExit(f"reference code differs from reference/SHA256SUMS: {bad[:10]}")
    for c in CONTEXTS[1:]:
        for d, *_ in REFERENCE:
            dest = pkg / c / "reference" / d
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(first / d, dest, symlinks=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="directory with the BRIGHT archives")
    ap.add_argument("--download", action="store_true", help="download missing BRIGHT archives into --raw")
    ap.add_argument("--out", type=Path, default=PKG_DEFAULT, help="package directory (default: this one)")
    ap.add_argument("--force", action="store_true", help="replace data already built")
    ap.add_argument("--skip", nargs="*", default=[], choices=["data", "checkpoints", "reference"])
    a = ap.parse_args()
    pkg = a.out.resolve()
    if not (pkg / "task.toml").is_file() or not (pkg / "splits").is_dir():
        raise SystemExit(f"{pkg} is not this task package")
    if "data" not in a.skip:
        build_data(pkg, a.raw.resolve(), a.download, a.force)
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
