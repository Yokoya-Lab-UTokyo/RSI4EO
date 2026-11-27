#!/usr/bin/env python3
"""Build the `lasers-full` Harbor task from the official LaSeRS release.

    python build.py --raw <LaSeRS dir> --out <task dir> [--download] [--hf-token TOKEN]

<LaSeRS dir> holds the two archives of https://huggingface.co/datasets/earth-insights/LaSeRS
unpacked: train/train/{annotations/train_data.json,images/} and
test/test/{annotations/test_*.json,images/}. With --download the archives are fetched (12.5 GB)
and unpacked there. <task dir> is created (it must not exist):

  environment/data/train/       23,939 labelled queries: images/, queries.json, annotations.json,
                                labels/<id>_<k>.png (one mask per target category, official order)
  environment/evaluator/val/    1,600 validation queries (from the official training set, whole
                                scenes), for the self-check only: inputs/{images,queries.json}, labels/
  tests/heldout/                the 1,158 official test queries, for the grader only
  */checkpoints/, */reference/  pretrained encoders and reference code, the same bytes in all three images
  mounts/checkpoints/hf/        Qwen3-VL 2B/4B/8B Instruct and SAM 2.1 (base+, large), bound
                                read-only into the containers by the compose files (31 GB)

splits/ gives, for every query id, its official annotation file and the index of the entry in it.
Images are the official files, unchanged. Masks are written as single-channel 8-bit PNGs
(1 = target). Downloads are checked against SHA256SUMS and hf_models.sha256. DINOv3 ViT-L/16
SAT-493M is gated on Hugging Face: request access at
https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and pass a token with
--hf-token or HF_TOKEN. Needs numpy, pillow and pycocotools.
"""
import argparse
import ast
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

HERE = Path(__file__).resolve().parent
CONTEXTS = ("environment", "environment/evaluator", "tests")
TOKEN = "${RSI4EO_MOUNTS:?run build.py first}"
DATASET = ("earth-insights/LaSeRS", "647b6ebe35cfbf044382094b64d04d27d278ef2a",
           {"train.tar.gz": "e1c984bea20391262a5874c75000f8bc09005de14a8b1078367f10f1de705526",
            "test.tar.gz": "305d76408aabd1f6c9b9bf6d4f1fc1be1ce7ba13f8f3ecd1a74685c1f8205399"})
SUBSET_NAMES = {"sematic_level": "semantic", "instance_level": "instance", "part_level": "part",
                "single_cate": "single", "multi_cate": "multiple", "explicit": "explicit",
                "implicit": "implicit", "short_query": "short", "long_query": "long"}

TORCH_WEIGHTS = ["resnet18-f37072fd.pth", "resnet34-b627a593.pth", "resnet50-0676ba61.pth", "resnet50-11ad3fa6.pth",
                 "resnet101-63fe2227.pth", "resnet101-cd907fc2.pth", "efficientnet_b0_rwightman-7f5810bc.pth"]
HF_ENCODERS = {  # directory under checkpoints/hf: (repository, revision, files); listed in SHA256SUMS
    "dinov2-large": ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
                     ["README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
    "dinov3-vitl16-pretrain-sat493m": ("facebook/dinov3-vitl16-pretrain-sat493m", "main",
                                       ["LICENSE.md", "README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
}
HF_MODELS = {  # directory under mounts/checkpoints/hf: (repository, commit); files and hashes in hf_models.sha256
    "Qwen3-VL-2B-Instruct": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "Qwen3-VL-4B-Instruct": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "Qwen3-VL-8B-Instruct": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    "sam2.1-hiera-base-plus": ("facebook/sam2.1-hiera-base-plus", "b7320756a13354e7530a63935656d35b2f91a290"),
    "sam2.1-hiera-large": ("facebook/sam2.1-hiera-large", "665f8e2ad61cf5f53d65644ff27c8ee525124610"),
}
REPOS = {  # directory under reference: (GitHub repository, commit)
    "dinov3": ("facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"),
    "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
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
        rel = rel.strip()
        out[rel[2:] if rel.startswith("./") else rel] = digest
    return out


def check_sums(root: Path, sums: dict[str, str] | None = None, prefix: str = "") -> None:
    sums = read_sums(root / "SHA256SUMS") if sums is None else sums
    bad = [rel for rel, d in sums.items() if not (root / rel[len(prefix):]).is_file() or sha256(root / rel[len(prefix):]) != d]
    if bad:
        sys.exit(f"{root}: {len(bad)} files missing or with another SHA-256 (e.g. {bad[:3]})")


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


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def replicate(out: Path, sub: str) -> None:
    """environment/<sub> -> the evaluator and grader build contexts (hard links where possible)."""
    src = out / "environment" / sub
    for ctx in CONTEXTS[1:]:
        for p in sorted(src.rglob("*")):
            q = out / ctx / sub / p.relative_to(src)
            if p.is_file() and not q.exists():
                link_or_copy(p, q)


# ----------------------------------------------------------------------------- weights and reference code

def checkpoints(out: Path, cache: Path, token: str | None) -> None:
    ck = out / "environment/checkpoints"
    for f in TORCH_WEIGHTS:
        fetch(f"https://download.pytorch.org/models/{f}", cache / "torch" / f)
        link_or_copy(cache / "torch" / f, ck / "torch/hub/checkpoints" / f)
    for d, (repo, rev, files) in HF_ENCODERS.items():
        for f in files:
            fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{f}", cache / "hf" / d / f, token)
            link_or_copy(cache / "hf" / d / f, ck / "hf" / d / f)
    check_sums(ck)
    replicate(out, "checkpoints")


def models(out: Path, cache: Path, token: str | None) -> None:
    """The vision-language models and SAM 2.1, outside the images (bound by the compose files)."""
    sums = read_sums(HERE / "hf_models.sha256")
    dst = out / "mounts/checkpoints"
    for rel in sums:
        _, d, f = rel.split("/", 2)
        repo, commit = HF_MODELS[d]
        fetch(f"https://huggingface.co/{repo}/resolve/{commit}/{f}", cache / rel, token)
        link_or_copy(cache / rel, dst / rel)
    check_sums(dst, sums)


def reference(out: Path, cache: Path) -> None:
    ref = out / "environment/reference"
    for d, (repo, commit) in REPOS.items():
        tgz = cache / "github" / f"{d}-{commit}.tar.gz"
        fetch(f"https://github.com/{repo}/archive/{commit}.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                if m.isfile():
                    dst = ref / d / m.name.split("/", 1)[1]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with t.extractfile(m) as f:
                        dst.write_bytes(f.read())
                    os.chmod(dst, 0o644)
    check_sums(ref)
    replicate(out, "reference")


# ----------------------------------------------------------------------------- data

def lit(v):
    return ast.literal_eval(v) if isinstance(v, str) else v


def norm(text: str) -> str:
    return " ".join(text.split())


def decode(rle, hw) -> np.ndarray:
    rle = lit(rle)
    if isinstance(rle.get("counts"), str):
        rle = {"size": rle["size"], "counts": rle["counts"].encode()}
    m = mask_utils.decode(rle)
    if m.shape != tuple(hw):
        sys.exit(f"mask {m.shape} != image {hw}")
    return m.astype(np.uint8)


def save_png(path: Path, m: np.ndarray) -> None:
    buf = io.BytesIO()
    Image.fromarray(m).save(buf, format="PNG", optimize=True)
    path.write_bytes(buf.getvalue())
    os.chmod(path, 0o644)


def kinds_of(e: dict) -> list[str]:
    return ["implicit" if e["is_implit"] else "explicit",
            "one target category" if len(lit(e["category"])) == 1 else "several target categories",
            "question" if e["query_type"] == "question" else "phrase"]


def dumps(obj, ascii_only: bool) -> bytes:
    return json.dumps(obj, ensure_ascii=ascii_only, indent=0).encode()


def write_set(rows, official, img_src: Path, inputs: Path, labels: Path, sealed: dict | None, train_ann: Path | None) -> list:
    queries, ann = [], {}
    labels.mkdir(parents=True, exist_ok=True)
    for qid, image, fname, index in rows:
        e = official[fname][int(index)]
        assert e["image_name"] == image, (qid, image)
        queries.append({"id": qid, "image": image, "query": e["description"]})
        link_or_copy(img_src / image, inputs / "images" / image)
        h, w = lit(e["size"])
        masks, cats = lit(e["mask"]), lit(e["category"])
        if len(masks) != len(cats):
            sys.exit(f"{qid}: {len(masks)} masks, {len(cats)} categories")
        for k, rle in enumerate(masks, 1):
            save_png(labels / f"{qid}_{k}.png", decode(rle, (h, w)))
        if sealed is not None:
            sealed[qid] = {"n_masks": len(masks), "subsets": None, "kinds": kinds_of(e)}   # subsets: filled by data()
        else:
            ann[qid] = {"targets": [{"category": c, "boxes": b} for c, b in zip(cats, lit(e["bbox"]))],
                        "answer": e["answer"], "implicit": str(e["is_implit"]) == "True",
                        "query_type": e["query_type"], "image_source": e["image_source"]}
    (inputs / "queries.json").write_bytes(dumps(queries, False))
    if train_ann is not None:
        train_ann.write_bytes(dumps(ann, False))
    return queries


def data(out: Path, raw: Path) -> None:
    off = {"train/annotations/train_data.json": json.loads((raw / "train/train/annotations/train_data.json").read_text())}
    subsets_of = defaultdict(set)
    for f in sorted((raw / "test/test/annotations").glob("test_*.json")):
        entries = json.loads(f.read_text())
        off[f"test/annotations/{f.name}"] = entries
        for e in entries:
            subsets_of[(e["image_name"], norm(e["description"]))].add(SUBSET_NAMES[f.stem[5:]])
    tr_img, te_img = raw / "train/train/images", raw / "test/test/images"

    d = out / "environment/data/train"
    write_set(read_split("labelled"), off, tr_img, d, d / "labels", None, d / "annotations.json")
    print(f"  train: {len(read_split('labelled'))} queries", flush=True)
    for split, base, img, all_subset in (("val", out / "environment/evaluator/val", tr_img, True),
                                          ("test", out / "tests/heldout", te_img, False)):
        rows = read_split(split)
        sealed = {}
        write_set(rows, off, img, base / "inputs", base / "labels", sealed, None)
        for qid, image, fname, index in rows:
            e = off[fname][int(index)]
            sealed[qid]["subsets"] = ["all"] if all_subset else sorted(subsets_of[(e["image_name"], norm(e["description"]))])
        p = base / "labels/annotations.json"
        p.write_bytes(dumps(sealed, True))
        os.chmod(p, 0o600)
        print(f"  {split}: {len(rows)} queries", flush=True)


def download_dataset(raw: Path, cache: Path) -> None:
    repo, rev, files = DATASET
    for name, digest in files.items():
        part = name.split(".")[0]
        if (raw / part / part).is_dir():
            continue
        fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}", cache / name)
        if sha256(cache / name) != digest:
            sys.exit(f"{cache / name}: SHA-256 differs from the release")
        tmp = raw / f"{part}.part"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(cache / name) as t:
            t.extractall(tmp, filter="data")
        os.replace(tmp, raw / part)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="directory with the unpacked LaSeRS archives")
    ap.add_argument("--out", required=True, type=Path, help="task directory to create")
    ap.add_argument("--download", action="store_true", help="download and unpack the LaSeRS archives into --raw")
    ap.add_argument("--cache", type=Path, help="where downloads are kept (default: <out>.downloads)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token (DINOv3 is gated)")
    args = ap.parse_args()
    cache = args.cache or args.out.with_name(args.out.name + ".downloads")
    if args.download:
        download_dataset(args.raw, cache)
    for p in ("train/train/annotations/train_data.json", "test/test/images"):
        if not (args.raw / p).exists():
            sys.exit(f"{args.raw / p} not found: --raw must hold the unpacked LaSeRS archives (or use --download)")
    if args.out.exists():
        sys.exit(f"{args.out} exists already")
    os.umask(0o022)
    args.out.mkdir(parents=True)
    print("== task files", flush=True)
    copy_skeleton(args.out)
    fill_compose(args.out)
    print("== checkpoints", flush=True)
    checkpoints(args.out, cache, args.hf_token)
    models(args.out, cache, args.hf_token)
    print("== reference code", flush=True)
    reference(args.out, cache)
    print("== data", flush=True)
    data(args.out, args.raw)
    for p in ("environment/methods/main/run.sh", "environment/methods/main/train.sh", "environment/tools/selfcheck",
              "tests/test.sh", "solution/solve.sh"):
        os.chmod(args.out / p, 0o755)
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
