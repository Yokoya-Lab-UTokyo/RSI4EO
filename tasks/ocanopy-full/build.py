"""Build this Open-Canopy task from the official dataset and the official pretrained weights.

    python build.py --raw RAW --out OUT [--download] [--workers N]

RAW holds the `canopy_height/` part of the Open-Canopy release (Hugging Face
`AI4Forest/Open-Canopy`): `geometries.geojson`, `forest_mask.parquet` and, for 2021, 2022 and
2023, `spot.vrt`, `lidar.vrt`, `lidar_classification.vrt` with the folders they point to (about
360 GB). `canopy_height/predictions` is not needed. With --download these are fetched first.

OUT becomes a complete task directory: a copy of this directory with the tiles, the height maps
and the pretrained weights filled in, ready for `harbor run --path OUT`. Each tile is the 1 km
square of an official tile of `geometries.geojson` (its split, its LiDAR year), cut from the
mosaics as

    <id>.tif           4 bands (red, green, blue, near infrared), uint8, 667 x 667 px at 1.5 m,
                       without georeferencing
    heights/<id>.png   canopy height in decimetres, 16-bit
    masks/<id>.png     1 where the height is scored: high vegetation (LiDAR class 5) or inside a
                       forest plot, and below 60 m

Tile ids are "t" + the first 10 hex digits of sha256("open-canopy-subset-v1:<year>_<X>_<Y>"), so
that file names carry no position. The tiles of each part are listed in splits/ (one id per line):

    labelled.txt     training tiles given with their height maps
    unlabelled.txt   training tiles given without (empty when every tile is labelled)
    val.txt          hidden validation tiles, used by the self-check service only
    test.txt         hidden test tiles, used for the final score only

These are the official train, val and test splits, less the few tiles whose image or height
window is incomplete.

Needs Python 3.9+, numpy, pillow, rasterio, geopandas (with pyarrow), shapely and
huggingface_hub. The DINOv3 weights are gated on Hugging Face: request access at
https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and log in (`hf auth login`)
before running. Everything downloaded is checked against the SHA256SUMS files of checkpoints/
and reference/.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIDES = ("environment", "environment/evaluator", "tests")
SALT = "open-canopy-subset-v1"
SIZE = 667                       # 1 km at 1.5 m
MAX_HEIGHT_DM = 600
YEARS = (2021, 2022, 2023)
# split -> (directory of the images, directory under which heights/ and masks/ go)
LAYOUT = {"train": ("environment/data/train/images", "environment/data/train"),
          "val": ("environment/evaluator/val/inputs", "environment/evaluator/val/labels"),
          "test": ("tests/heldout/inputs", "tests/heldout/labels")}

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
    snapshot_download("AI4Forest/Open-Canopy", repo_type="dataset", local_dir=raw.parent, max_workers=8,
                      allow_patterns=["canopy_height/geometries.geojson", "canopy_height/forest_mask.parquet"]
                      + [f"canopy_height/{y}/*" for y in YEARS])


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


_state = {}


def _init(raw: str) -> None:
    import geopandas as gpd
    import rasterio
    raw = Path(raw)
    _state["src"] = {(y, k): rasterio.open(raw / str(y) / f"{k}.vrt")
                     for y in YEARS for k in ("spot", "lidar", "lidar_classification")}
    forest = gpd.read_parquet(raw / "forest_mask.parquet", columns=["geometry"])
    _state["forest"], _state["sindex"] = forest, forest.sindex


def _tile(job):
    """Cut one tile and write its image (and its height and mask when labelled) into the task."""
    out, tile_id, year, bounds, image_path, label_root = job
    import rasterio
    from PIL import Image
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from shapely.geometry import box
    windows = {}
    for k in ("spot", "lidar", "lidar_classification"):
        src = _state["src"][(year, k)]
        r, c = src.index(bounds[0], bounds[3])
        if r < 0 or c < 0 or r + SIZE > src.height or c + SIZE > src.width:
            return tile_id, "outside the mosaic"
        windows[k] = src.read(window=Window(c, r, SIZE, SIZE))
        if k == "spot":
            transform = src.window_transform(Window(c, r, SIZE, SIZE))
    image, height, cls = windows["spot"], windows["lidar"][0], windows["lidar_classification"][0]
    if (image.max(axis=0) == 0).mean() > 0.01:
        return tile_id, "image has empty pixels"
    profile = dict(driver="GTiff", height=SIZE, width=SIZE,           # no crs, no transform: see the docstring
                   compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    image_path = Path(out) / image_path / f"{tile_id}.tif"
    with rasterio.open(image_path, "w", count=4, dtype="uint8", **profile) as dst:
        dst.write(image)
    image_path.chmod(0o644)
    if label_root:
        geoms = _state["forest"].geometry.iloc[_state["sindex"].query(box(*bounds))]
        forest = rasterize([(g, 1) for g in geoms], out_shape=(SIZE, SIZE), transform=transform, fill=0,
                           dtype=np.uint8).astype(bool) if len(geoms) else np.zeros((SIZE, SIZE), bool)
        mask = ((cls == 5) | forest) & (height < MAX_HEIGHT_DM)
        for sub, array in (("heights", height.astype(np.uint16)), ("masks", mask.astype(np.uint8))):
            p = Path(out) / label_root / sub / f"{tile_id}.png"
            Image.fromarray(array).save(p, format="PNG")
            p.chmod(0o644)
    return tile_id, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="the canopy_height/ folder of Open-Canopy (see above)")
    ap.add_argument("--out", type=Path, required=True, help="new task directory to write")
    ap.add_argument("--download", action="store_true", help="download canopy_height/ into --raw first")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "rsi4eo-tasks",
                    help="where downloaded weights and reference code are kept, shared by the tasks (default: %(default)s)")
    a = ap.parse_args()
    os.umask(0o022)
    raw, out = a.raw.resolve(), a.out.resolve()
    if a.download:
        download_raw(raw)
    split = {k: (HERE / "splits" / f"{k}.txt").read_text().split() for k in ("labelled", "unlabelled", "val", "test")}
    wanted = {"train": set(split["labelled"]) | set(split["unlabelled"]), "val": set(split["val"]), "test": set(split["test"])}
    labelled = set(split["labelled"]) | wanted["val"] | wanted["test"]

    tiles = {}                       # anonymous id -> (official split, year, bounds)
    for f in json.load(open(raw / "geometries.geojson"))["features"]:
        p = f["properties"]
        if p["split"] not in wanted:
            continue
        xs = [c[0] for c in f["geometry"]["coordinates"][0]]
        ys = [c[1] for c in f["geometry"]["coordinates"][0]]
        anon = "t" + hashlib.sha256(f"{SALT}:{p['lidar_year']}_{p['X']}_{p['Y']}".encode()).hexdigest()[:10]
        tiles[anon] = (p["split"], int(p["lidar_year"]), (min(xs), min(ys), max(xs), max(ys)))
    for part, ids in wanted.items():
        wrong = [i for i in ids if i not in tiles or tiles[i][0] != part]
        if wrong:
            raise SystemExit(f"{part}: {len(wrong)} tiles not in the official {part} split, for example {sorted(wrong)[:5]}")

    copy_task(out)
    jobs = []
    for part, (image_dir, label_root) in LAYOUT.items():
        (out / image_dir).mkdir(parents=True, exist_ok=True)
        for sub in ("heights", "masks"):
            (out / label_root / sub).mkdir(parents=True, exist_ok=True)
        jobs += [(str(out), i, tiles[i][1], tiles[i][2], image_dir, label_root if i in labelled else None)
                 for i in sorted(wanted[part])]
    failed = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(raw),)) as ex:
        for n, (tile_id, why) in enumerate(ex.map(_tile, jobs, chunksize=8), 1):
            if why:
                failed.append((tile_id, why))
            if n % 2000 == 0:
                print(f"{n}/{len(jobs)} tiles", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} listed tiles could not be cut, for example {failed[:5]}")
    write_text(out / "SELECTION.txt", "\n".join(sorted(split["labelled"])) + "\n"
               if split["unlabelled"] else "all training tiles are labelled\n")

    weights, reference = fetch_weights(a.cache.resolve()), fetch_reference(a.cache.resolve())
    for side in SIDES:
        for src_root, name in ((weights, "checkpoints"), (reference, "reference")):
            for src in src_root.rglob("*"):
                if src.is_file():
                    place(src, out / side / name / src.relative_to(src_root))
    import subprocess, sys as _sys
    if subprocess.run([_sys.executable, str(out / "check_common.py")]).returncode:
        raise SystemExit("check_common.py found files that differ between the images")
    print(f"done: {out} ({len(jobs)} tiles)")


if __name__ == "__main__":
    main()
