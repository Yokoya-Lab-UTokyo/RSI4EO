#!/usr/bin/env python3
"""Build the `whustereo-full` Harbor task from the official WHU-Stereo release.

    python build.py --raw <WHU-Stereo dir> --out <task dir> [--hf-token TOKEN]

<WHU-Stereo dir> is the unpacked official archive: it contains the folder `experimental data`
(with `with ground truth/{train,val,test}/{left,right,disp}` and `without ground truth/{left,right}`).
<task dir> is created (it must not exist) and ends up as a complete Harbor task:

  environment/data/train/       1,220 labelled pairs: inputs/{left,right}/<id>.tif, labels/<id>.tif, cities.json
  environment/data/unlabelled/  233 pairs without ground truth: {left,right}/u<nnn>.tif
  environment/evaluator/val/    122 validation pairs (inputs/, labels/), for the self-check only
  tests/heldout/                415 test pairs (inputs/, labels/), for the grader only
  */checkpoints/, */reference/  pretrained encoders and reference code, the same bytes in all three images

Which official file goes where is listed in splits/ (labelled, unlabelled, val, test). Pairs are
rewritten as plain single-page TIFFs (uint16 images, float32 disparities) without georeferencing.

Downloads (public): torchvision ResNet / EfficientNet-B0 weights, DINOv2 ViT-L (Hugging Face),
and the DINOv3, DINOv2 and WHU-Stereo source code from GitHub at fixed commits. DINOv3 ViT-L/16
SAT-493M is gated on Hugging Face: request access at
https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and pass a token with
--hf-token or the HF_TOKEN environment variable. Every downloaded file is checked against the
SHA256SUMS of the task. Needs numpy and tifffile.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
CONTEXTS = ("environment", "environment/evaluator", "tests")
CITY = {"SG": "Shaoguan", "KM": "Kunming", "YD": "Yingde", "QC": "Qichun", "WH": "Wuhan", "HY": "Hengyang",
        "LS": "Laoshan", "JN": "Jinan"}

TORCH_WEIGHTS = ["resnet18-f37072fd.pth", "resnet34-b627a593.pth", "resnet50-0676ba61.pth", "resnet50-11ad3fa6.pth",
                 "resnet101-63fe2227.pth", "resnet101-cd907fc2.pth", "efficientnet_b0_rwightman-7f5810bc.pth"]
HF_MODELS = {  # directory under checkpoints/hf: (repository, revision, files)
    "dinov2-large": ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
                     ["README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
    "dinov3-vitl16-pretrain-sat493m": ("facebook/dinov3-vitl16-pretrain-sat493m", "main",
                                       ["LICENSE.md", "README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
}
REPOS = {  # directory under reference: (GitHub repository, commit, which files)
    "dinov3": ("facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751", None),
    "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8", None),
    "WHU-Stereo": ("Sheng029/WHU-Stereo", "2acd287564911b1aa8e8e1aa63343f76f9f2eed5",
                   lambda rel: rel == "README.md" or (rel.split("/")[0] in ("StereoNet", "PSMNet", "HMSMNet") and rel.endswith(".py"))),
}


# ----------------------------------------------------------------------------- helpers

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, token: str | None = None) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    tmp = dest.with_name(dest.name + ".part")
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    os.replace(tmp, dest)


def read_sums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        digest, rel = line.split(None, 1)
        out[rel.strip()[2:] if rel.strip().startswith("./") else rel.strip()] = digest
    return out


def check_sums(root: Path) -> None:
    sums = read_sums(root / "SHA256SUMS")
    have = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "PLACEHOLDER")}
    bad = [rel for rel, d in sums.items() if not (root / rel).is_file() or sha256(root / rel) != d]
    extra = sorted(have - set(sums))
    if bad or extra:
        sys.exit(f"{root}: {len(bad)} files missing or with another SHA-256 (e.g. {bad[:3]}), {len(extra)} files not listed (e.g. {extra[:3]})")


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


def replicate(out: Path, sub: str) -> None:
    """environment/<sub> -> the evaluator and grader build contexts (hard links where possible)."""
    src = out / "environment" / sub
    for ctx in CONTEXTS[1:]:
        dst = out / ctx / sub
        for p in sorted(src.rglob("*")):
            if p.is_dir():
                continue
            q = dst / p.relative_to(src)
            if q.exists():
                continue                      # README.md, SHA256SUMS: already there, identical
            q.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, q)
            except OSError:
                shutil.copy2(p, q)


# ----------------------------------------------------------------------------- weights and reference code

def checkpoints(out: Path, cache: Path, token: str | None) -> None:
    ck = out / "environment/checkpoints"
    (ck / "torch/hub/checkpoints").mkdir(parents=True, exist_ok=True)
    for f in TORCH_WEIGHTS:
        fetch(f"https://download.pytorch.org/models/{f}", cache / "torch" / f)
        shutil.copy2(cache / "torch" / f, ck / "torch/hub/checkpoints" / f)
    for d, (repo, rev, files) in HF_MODELS.items():
        for f in files:
            fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{f}", cache / "hf" / d / f, token)
            (ck / "hf" / d).mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / "hf" / d / f, ck / "hf" / d / f)
    check_sums(ck)
    replicate(out, "checkpoints")


def reference(out: Path, cache: Path) -> None:
    ref = out / "environment/reference"
    for d, (repo, commit, keep) in REPOS.items():
        tgz = cache / "github" / f"{d}-{commit}.tar.gz"
        fetch(f"https://github.com/{repo}/archive/{commit}.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                if not m.isfile():
                    continue
                rel = m.name.split("/", 1)[1]
                if keep is not None and not keep(rel):
                    continue
                dst = ref / d / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as f:
                    dst.write_bytes(f.read())
                os.chmod(dst, 0o644)
    check_sums(ref)
    replicate(out, "reference")


# ----------------------------------------------------------------------------- data

def place(src: Path, dst: Path, kind: str) -> None:
    """A plain TIFF: the GeoTIFF tags of the source are dropped."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = tifffile.imread(src)
    arr = arr.astype(np.float32) if kind == "disp" else arr.astype(np.uint16)
    if arr.shape != (1024, 1024):
        sys.exit(f"{src}: shape {arr.shape}")
    tifffile.imwrite(dst, arr, metadata=None)
    os.chmod(dst, 0o644)


def city_of(rel: str) -> str:
    return CITY[Path(rel).name.split("_")[0].upper()]


def data(out: Path, src: Path) -> None:
    root = out / "environment/data/train"
    cities = {}
    for pid, left, right, disp in read_split("labelled"):
        cities[pid] = city_of(left)
        place(src / left, root / "inputs/left" / f"{pid}.tif", "left")
        place(src / right, root / "inputs/right" / f"{pid}.tif", "right")
        place(src / disp, root / "labels" / f"{pid}.tif", "disp")
    (root / "cities.json").write_text(json.dumps(cities, indent=1, sort_keys=True))
    print(f"  train: {len(cities)} pairs", flush=True)
    for split, dest in (("val", out / "environment/evaluator/val"), ("test", out / "tests/heldout")):
        cities = {}
        for pid, left, right, disp in read_split(split):
            cities[pid] = city_of(left)
            place(src / left, dest / "inputs/left" / f"{pid}.tif", "left")
            place(src / right, dest / "inputs/right" / f"{pid}.tif", "right")
            place(src / disp, dest / "labels" / f"{pid}.tif", "disp")
        (dest / "labels/cities.json").write_text(json.dumps(cities, indent=1, sort_keys=True))
        print(f"  {split}: {len(cities)} pairs", flush=True)
    root = out / "environment/data/unlabelled"
    rows = read_split("unlabelled")
    for pid, left, right in rows:
        place(src / left, root / "left" / f"{pid}.tif", "left")
        place(src / right, root / "right" / f"{pid}.tif", "right")
    print(f"  unlabelled: {len(rows)} pairs", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="unpacked official WHU-Stereo archive")
    ap.add_argument("--out", required=True, type=Path, help="task directory to create")
    ap.add_argument("--cache", type=Path, help="where downloads are kept (default: <out>.downloads)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token (DINOv3 is gated)")
    args = ap.parse_args()
    src = args.raw / "experimental data" if (args.raw / "experimental data").is_dir() else args.raw
    for d in ("with ground truth/train/left", "with ground truth/test/disp", "without ground truth/left"):
        if not (src / d).is_dir():
            sys.exit(f"{src / d} not found: --raw must be the unpacked WHU-Stereo archive (see README.md)")
    if args.out.exists():
        sys.exit(f"{args.out} exists already")
    cache = args.cache or args.out.with_name(args.out.name + ".downloads")
    os.umask(0o022)
    args.out.mkdir(parents=True)
    print("== task files", flush=True)
    copy_skeleton(args.out)
    print("== checkpoints", flush=True)
    checkpoints(args.out, cache, args.hf_token)
    print("== reference code", flush=True)
    reference(args.out, cache)
    print("== data", flush=True)
    data(args.out, src)
    for p in ("environment/methods/main/run.sh", "environment/methods/main/train.sh", "environment/tools/selfcheck",
              "tests/test.sh", "solution/solve.sh"):
        os.chmod(args.out / p, 0o755)
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
