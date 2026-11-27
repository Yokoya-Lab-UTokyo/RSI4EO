"""Build this task from the dataset's own release and the official pretrained weights.

    python build.py --raw RAW --out OUT [--skip-weights]
    python build.py --example --raw RAW --out OUT [--skip-weights]

TEMPLATE: this skeleton builds a small synthetic example task, so that the whole template can be
tried before any real data is in it. To make your own task, change the three places marked
FILL: CLASSES, check_raw() and write_sample(). Everything else (copying the task, placing the
weights and the reference code in the three images, checking the shared files) works as is.

RAW holds the dataset as its publisher distributes it. With --example, a synthetic dataset is
generated into RAW first (a few hundred kilobytes).

OUT becomes a complete task directory: a copy of this directory with the data, the labels and
the pretrained weights filled in, ready for `harbor run --path OUT`. Which sample goes where is
listed in splits/ (one sample id per line):

    labelled.txt     training samples given with their labels
    unlabelled.txt   training samples given without labels (empty when every sample is labelled)
    val.txt          hidden validation samples, used by the self-check service only
    test.txt         hidden test samples, used for the final score only

Needs Python 3.9+, numpy, pillow and huggingface_hub. The DINOv3 weights are gated on Hugging
Face: request access at https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and log
in (`hf auth login`) before running. Everything downloaded is checked against the SHA256SUMS
files of checkpoints/ and reference/. --skip-weights leaves them out: the task then builds and
grades, but the starter cannot load its encoder, so use it only to try the plumbing.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SIDES = ("environment", "environment/evaluator", "tests")
# Where each part goes. Only the agent's image gets train/ and unlabeled/; the validation set
# exists only in the self-check's image and the test set only in the grader's.
SET_DIRS = {"labelled": "environment/data/train", "unlabelled": "environment/data/unlabeled",
            "val": "environment/evaluator/val", "test": "tests/heldout"}

CLASSES = ["background", "building", "water"]          # FILL: written to data/classes.json

# Pretrained weights and reference code, pinned; checked against checkpoints/SHA256SUMS and reference/SHA256SUMS.
HF_MODELS = {
    "dinov3-vitl16-pretrain-sat493m": ("facebook/dinov3-vitl16-pretrain-sat493m", "f692fa42da72c6797b67cd73494a168d1120d3ee",
                                       ["LICENSE.md", "README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
    "dinov2-large": ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
                     ["README.md", "config.json", "model.safetensors", "preprocessor_config.json"]),
}
TORCHVISION = ["resnet18-f37072fd.pth", "resnet34-b627a593.pth", "resnet50-0676ba61.pth", "resnet50-11ad3fa6.pth",
               "resnet101-63fe2227.pth", "resnet101-cd907fc2.pth", "efficientnet_b0_rwightman-7f5810bc.pth"]
REFERENCE = {"dinov3": ("facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"),
             "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8")}


# ---------------------------------------------------------------------------------------------
# The task's own part (FILL)
# ---------------------------------------------------------------------------------------------

def check_raw(raw: Path, ids: list[str]) -> None:
    """FILL: fail early, before anything is written, if RAW is not the release you expect
    (missing files, wrong version). Checking a published checksum of the archive is best."""
    missing = [i for i in ids if not (raw / "images" / f"{i}.png").exists() or not (raw / "labels" / f"{i}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} samples missing under {raw}, for example {missing[:5]}")


def write_sample(raw: Path, sample_id: str, inputs: Path, labels: Path | None) -> None:
    """FILL: write one sample into a set directory, in the format instruction.md describes.

    inputs/ receives what the pipeline reads; labels/ (None for unlabelled samples) receives
    what task_metric.score() reads. Convert here, not in the starter: the hidden sets have to be
    in exactly the format the agent sees in /app/data/train.
    """
    place(raw / "images" / f"{sample_id}.png", inputs / f"{sample_id}.png")
    if labels is not None:
        place(raw / "labels" / f"{sample_id}.png", labels / f"{sample_id}.png")


def make_example_raw(raw: Path, ids: list[str]) -> None:
    """The synthetic example dataset: 128 x 128 RGB tiles with rectangles ("building") and
    discs ("water") on a noisy background, and their label masks."""
    for i in ids:
        rng = np.random.default_rng(int(hashlib.sha256(i.encode()).hexdigest()[:8], 16))
        label = np.zeros((128, 128), dtype=np.uint8)
        for _ in range(rng.integers(1, 4)):
            r, c = rng.integers(0, 100, size=2)
            h, w = rng.integers(10, 28, size=2)
            label[r:r + h, c:c + w] = 1
        yy, xx = np.mgrid[:128, :128]
        for _ in range(rng.integers(0, 3)):
            r, c, rad = *rng.integers(10, 118, size=2), rng.integers(6, 20)
            label[(yy - r) ** 2 + (xx - c) ** 2 < rad ** 2] = 2
        colours = np.array([[110, 140, 90], [200, 190, 180], [40, 70, 120]], dtype=np.float32)
        image = colours[label] + rng.normal(0, 18, size=(128, 128, 3))
        (raw / "images").mkdir(parents=True, exist_ok=True)
        (raw / "labels").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(raw / "images" / f"{i}.png")
        Image.fromarray(label).save(raw / "labels" / f"{i}.png")


# ---------------------------------------------------------------------------------------------
# The same for every task
# ---------------------------------------------------------------------------------------------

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
    shutil.copytree(HERE, out, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", ".cache", "build.py", "splits"))
    for script in ("environment/methods/main/run.sh", "environment/methods/main/train.sh",
                   "environment/tools/selfcheck", "tests/test.sh", "solution/solve.sh"):
        (out / script).chmod(0o755)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="the dataset's own files (see above)")
    ap.add_argument("--out", type=Path, required=True, help="new task directory to write")
    ap.add_argument("--example", action="store_true", help="generate the synthetic example dataset into --raw first")
    ap.add_argument("--skip-weights", action="store_true", help="leave the pretrained weights and reference code out")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "rsi4eo-tasks",
                    help="where downloaded weights and reference code are kept, shared by the tasks (default: %(default)s)")
    a = ap.parse_args()
    os.umask(0o022)
    raw, out = a.raw.resolve(), a.out.resolve()
    split = {k: (HERE / "splits" / f"{k}.txt").read_text().split() for k in SET_DIRS}
    every = [i for ids in split.values() for i in ids]
    if len(every) != len(set(every)):
        raise SystemExit("a sample is listed in more than one split")
    if a.example:
        make_example_raw(raw, every)
    check_raw(raw, every)

    copy_task(out)
    for part, rel in SET_DIRS.items():
        root = out / rel
        labels = None if part == "unlabelled" else root / "labels"
        for i in split[part]:
            write_sample(raw, i, root / "inputs", labels)
        print(f"{part}: {len(split[part])} samples", flush=True)
    write_text(out / "environment" / "data" / "classes.json",
               json.dumps({"classes": {str(i): c for i, c in enumerate(CLASSES)}}, indent=1) + "\n")

    if not a.skip_weights:
        cache = a.cache.resolve()
        weights, reference = fetch_weights(cache), fetch_reference(cache)
        for side in SIDES:
            for src_root, name in ((weights, "checkpoints"), (reference, "reference")):
                for src in src_root.rglob("*"):
                    if src.is_file():
                        place(src, out / side / name / src.relative_to(src_root))
    if subprocess.run([sys.executable, str(out / "check_common.py")]).returncode:
        raise SystemExit("check_common.py found files that differ between the images")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
