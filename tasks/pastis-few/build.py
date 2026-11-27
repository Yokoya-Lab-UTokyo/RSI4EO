"""Build this PASTIS task from the official dataset and the official pretrained weights.

    python build.py --raw RAW --out OUT [--download]

RAW holds the PASTIS release (IGN, Hugging Face `IGNF/PASTIS-HD`): `metadata.geojson`,
`DATA_S2/S2_<id>.npy` and `ANNOTATIONS/TARGET_<id>.npy` (the SPOT and Sentinel-1 folders are
not used). With --download these are fetched into RAW first (about 39 GB).

OUT becomes a complete task directory: a copy of this directory with the data, the labels and
the pretrained weights filled in, ready for `harbor run --path OUT`. The samples of each part
are listed in splits/ (one patch id per line):

    labelled.txt     training series given with their labels
    unlabelled.txt   training series given without labels (empty when every series is labelled)
    val.txt          hidden validation series, used by the self-check service only
    test.txt         hidden test series, used for the final score only

These are the dataset's folds 1-3 (training), 4 (validation) and 5 (test).

Needs Python 3.9+, numpy, pillow and huggingface_hub. The DINOv3 weights are gated on Hugging
Face: request access at https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and log
in (`hf auth login`) before running. Everything downloaded is checked against the SHA256SUMS
files of checkpoints/ and reference/.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SIDES = ("environment", "environment/evaluator", "tests")
SET_DIRS = {"train": "environment/data/train", "val": "environment/evaluator/val", "test": "tests/heldout"}
FEW_SELECTION_HEADER = "# seed pastis-few-v1, draw 1\n"
CLASSES = ["background", "meadow", "soft winter wheat", "corn", "winter barley", "winter rapeseed",
           "spring barley", "sunflower", "grapevine", "beet", "winter triticale", "winter durum wheat",
           "fruits, vegetables, flowers", "potatoes", "leguminous fodder", "soybeans", "orchard",
           "mixed cereal", "sorghum"]
FOLDS = {"train": (1, 2, 3), "val": (4,), "test": (5,)}

# Pretrained weights and reference code, pinned; checked against checkpoints/SHA256SUMS and reference/SHA256SUMS.
HF_MODELS = {
    "dinov3-vitl16-pretrain-sat493m": ("facebook/dinov3-vitl16-pretrain-sat493m", "main",
                                       ["LICENSE.md", "README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
    "dinov2-large": ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
                     ["README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
}
TORCHVISION = ["resnet18-f37072fd.pth", "resnet34-b627a593.pth", "resnet50-0676ba61.pth", "resnet50-11ad3fa6.pth",
               "resnet101-63fe2227.pth", "resnet101-cd907fc2.pth", "efficientnet_b0_rwightman-7f5810bc.pth"]
REFERENCE = {"dinov3": ("facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"),
             "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8")}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sums(path: Path) -> dict:
    return {line.split("  ", 1)[1][2:]: line.split("  ", 1)[0] for line in path.read_text().splitlines() if line}


def place(src: Path, dst: Path) -> None:
    """Hard-link src to dst (copy across file systems), world-readable."""
    src = Path(src).resolve()                  # the Hugging Face cache hands out symbolic links
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)
    os.chmod(dst, os.stat(dst).st_mode | 0o444)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o644)


def download_raw(raw: Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download("IGNF/PASTIS-HD", repo_type="dataset", local_dir=raw, max_workers=8,
                      allow_patterns=["DATA_S2/*", "ANNOTATIONS/*", "metadata.geojson", "README.md"])


def fetch_weights(cache: Path) -> Path:
    """Weights in the layout of checkpoints/ under cache/checkpoints, checked against SHA256SUMS."""
    from huggingface_hub import hf_hub_download
    root = cache / "checkpoints"
    for name, (repo, revision, files) in HF_MODELS.items():
        for f in files:
            dst = root / "hf" / name / f
            if not dst.exists():
                place(Path(hf_hub_download(repo, f, revision=revision, cache_dir=cache / "hf-cache")), dst)
    for f in TORCHVISION:
        dst = root / "torch" / "hub" / "checkpoints" / f
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"https://download.pytorch.org/models/{f}", dst.with_suffix(".part"))
            os.replace(dst.with_suffix(".part"), dst)
    want = sums(HERE / "environment" / "checkpoints" / "SHA256SUMS")
    bad = [rel for rel in want if rel != "README.md" and (not (root / rel).exists() or sha256(root / rel) != want[rel])]
    if bad:
        raise SystemExit(f"pretrained weights differ from checkpoints/SHA256SUMS: {bad}")
    return root


def fetch_reference(cache: Path) -> Path:
    """The two source trees at their pinned commits under cache/reference, checked against SHA256SUMS."""
    root = cache / "reference"
    for name, (repo, commit) in REFERENCE.items():
        if (root / name).exists():
            continue
        data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=300).read()
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for m in t.getmembers():
                if m.isfile():
                    dst = root / name / m.name.split("/", 1)[1]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(t.extractfile(m).read())
    want = sums(HERE / "environment" / "reference" / "SHA256SUMS")
    have = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    bad = [rel for rel in want if rel != "README.md" and (not (root / rel).exists() or sha256(root / rel) != want[rel])]
    extra = sorted(have - set(want))
    if bad or extra:
        raise SystemExit(f"reference code differs from reference/SHA256SUMS: {bad} {extra}")
    return root


def copy_task(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    shutil.copytree(HERE, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", ".cache"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="official PASTIS files (see above)")
    ap.add_argument("--out", type=Path, required=True, help="new task directory to write")
    ap.add_argument("--download", action="store_true", help="download the PASTIS files into --raw first")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "rsi4eo-tasks",
                    help="where downloaded weights and reference code are kept, shared by the tasks (default: %(default)s)")
    a = ap.parse_args()
    os.umask(0o022)
    raw, out = a.raw.resolve(), a.out.resolve()
    if a.download:
        download_raw(raw)
    split = {k: (HERE / "splits" / f"{k}.txt").read_text().split() for k in ("labelled", "unlabelled", "val", "test")}
    ids = {"train": sorted(split["labelled"] + split["unlabelled"], key=int), "val": split["val"], "test": split["test"]}
    few = bool(split["unlabelled"])

    meta = {}
    for f in json.load(open(raw / "metadata.geojson"))["features"]:
        p = f["properties"]
        meta[str(p["ID_PATCH"])] = {"fold": int(p["Fold"]), "tile": p["TILE"],
                                    "dates": [int(v) for _, v in sorted(p["dates-S2"].items(), key=lambda kv: int(kv[0]))]}
    for part, folds in FOLDS.items():
        wrong = [i for i in ids[part] if meta[i]["fold"] not in folds]
        if wrong:
            raise SystemExit(f"{part}: series outside folds {folds}: {wrong[:5]}")
    missing = [i for v in ids.values() for i in v
               if not (raw / "DATA_S2" / f"S2_{i}.npy").exists() or not (raw / "ANNOTATIONS" / f"TARGET_{i}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} series missing under {raw}, for example {missing[:5]}")

    copy_task(out)
    for part, rel in SET_DIRS.items():
        root = out / rel
        for i in ids[part]:
            place(raw / "DATA_S2" / f"S2_{i}.npy", root / "inputs" / f"S2_{i}.npy")
        write_text(root / "inputs" / "metadata.json",
                   json.dumps({i: {"tile": meta[i]["tile"], "dates": meta[i]["dates"]} for i in ids[part]}, indent=0))
        (root / "labels").mkdir(parents=True, exist_ok=True)
        for i in (split["labelled"] if part == "train" else ids[part]):
            label = np.load(raw / "ANNOTATIONS" / f"TARGET_{i}.npy")[0].astype(np.uint8)   # semantic channel
            Image.fromarray(label).save(root / "labels" / f"{i}.png")
            (root / "labels" / f"{i}.png").chmod(0o644)
        print(f"{part}: {len(ids[part])} series, {len(os.listdir(root / 'labels'))} labels", flush=True)
    write_text(out / "environment" / "data" / "classes.json",
               json.dumps({"classes": {str(i): c for i, c in enumerate(CLASSES)}, "void_label": 19}, indent=1))
    write_text(out / "SELECTION.txt", FEW_SELECTION_HEADER + "\n".join(sorted(split["labelled"], key=int)) + "\n"
               if few else "all training series are labelled\n")

    cache = a.cache.resolve()
    weights, reference = fetch_weights(cache), fetch_reference(cache)
    for side in SIDES:
        for src_root, name in ((weights, "checkpoints"), (reference, "reference")):
            for src in src_root.rglob("*"):
                if src.is_file():
                    place(src, out / side / name / src.relative_to(src_root))
    import subprocess, sys as _sys
    if subprocess.run([_sys.executable, str(out / "check_common.py")]).returncode:
        raise SystemExit("check_common.py found files that differ between the images")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
