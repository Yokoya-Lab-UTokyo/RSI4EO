#!/usr/bin/env python3
"""Build the `citynav-full` Harbor task from the official CityNav data and the SensatUrban point clouds.

    python build.py --citynav <CityNav dir> --sensaturban <SensatUrban dir> --out <task dir> [--hf-token TOKEN]

<CityNav dir> is a clone of https://github.com/water-cookie/citynav with its data archive
(data.tar.gz, linked from that README) unpacked into data/: data/citynav/citynav_*.json,
data/cityrefer/{objects,processed_descriptions}.json and data/gsam/full_scan_(100, 240, 410).npz.
<SensatUrban dir> holds the SensatUrban .ply files (searched recursively), which are available
from https://github.com/QingyongHu/SensatUrban after a request form; their licence does not allow
redistribution, which is why this task ships without data. <task dir> is created (it must not exist):

  environment/data/train/       22,001 training episodes (episodes.json, objects.json, scenes.json)
                                and the rasters of the 24 training scenes (scenes/<block>/)
  environment/evaluator/val/    2,826 validation episodes on 4 scenes, for the self-check only
  tests/heldout/                5,311 test episodes on 6 scenes, for the grader only
  */checkpoints/, */reference/  pretrained encoders and reference code, the same bytes in all three images
  mounts/checkpoints/hf/        Qwen3-VL 2B/4B/8B Instruct, bound read-only by the compose files (29 GB)

Episodes are the official evaluation episodes (main_goal_predictor.py --altitude 50): human
trajectories at 50 m above ground, without those whose final marker is more than 30 m from the
target or whose lookahead teacher needs more than 500 actions; splits/ lists them and the build
stops if they differ. Rasters re-implement the official rasterize.py: 0.1 m cells over the
official map bounds, maximum Z and mean RGB per cell, -1 where a cell has no point. Validation and
test scenes and episodes get anonymous names, and their GSAM caches keep only the phrases of their
episodes. DINOv3 ViT-L/16 SAT-493M is gated on Hugging Face: request access at
https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and pass a token with --hf-token
or HF_TOKEN. Needs numpy, opencv-python and plyfile.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTEXTS = ("environment", "environment/evaluator", "tests")
TOKEN = "${RSI4EO_MOUNTS:?run build.py first}"
CITYNAV_FILES = {  # the official data the build reads, under <CityNav dir>/data
    "citynav/citynav_train_seen.json": "bfaabed32d56aad723dfeedf9a95a0db47b35d64264b4432c5cc37b8ad1cb245",
    "citynav/citynav_val_unseen.json": "721ddd3fbeb28cd741ddbce5f925addbaf8dd43b48fe439ccee77bb3fae004ad",
    "citynav/citynav_test_unseen.json": "deabcd13164492b5c6aecdbb72490fd864c25d4169b3975c3cf8f90e3e73d66d",
    "cityrefer/objects.json": "f71ef8117f34434b77b9f608a6232a2efd48553db0d922974d91e17babd7bf74",
    "cityrefer/processed_descriptions.json": "2e9387bc22d89ac9a7d3b757474e7da9bef032e493d879949c7c0ab1350bff46",
    "gsam/full_scan_(100, 240, 410).npz": "a71cc51e6c75f0431855123b52d2fe3e68db47b68b1d3e59e430288331383d8a",
}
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
}
REPOS = {  # directory under reference: (GitHub repository, commit)
    "dinov3": ("facebookresearch/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"),
    "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
}
ALTITUDE, RES = 50.0, 0.1
SPLITS = {"train": "train_seen", "val": "val_unseen", "test": "test_unseen"}
SPLIT_FILE = {"train": "labelled", "val": "val", "test": "test"}
PUBLIC = ("episode_id", "scene", "description", "target", "landmarks", "surroundings", "start_pose")

# Ground level and map bounds (x_min, y_min, x_max, y_max) of the SensatUrban blocks, from the
# official CityNav code (github.com/water-cookie/citynav, MIT licence, see THIRD_PARTY_NOTICES.md),
# gsamllavanav/mapdata.py. The rasters, the GSAM cache and the official code all index into these bounds.
GROUND_LEVEL = {
    'birmingham_block_8': 9.767633576781428, 'birmingham_block_5': 9.035724612581797,
    'cambridge_block_4': 37.4447906884959, 'cambridge_block_32': 37.43283726180316,
    'cambridge_block_2': 37.619963888870764, 'birmingham_block_10': 8.163523742999931,
    'birmingham_block_4': 12.510308110043573, 'cambridge_block_12': 41.64058599525279,
    'cambridge_block_14': 43.83640200944717, 'birmingham_block_9': 9.839007739084987,
    'cambridge_block_25': 40.61091891460477, 'cambridge_block_9': 38.49224945510375,
    'cambridge_block_17': 35.684234558137426, 'cambridge_block_27': 40.6977502452132,
    'cambridge_block_8': 41.62273423227555, 'cambridge_block_28': 31.608505851194376,
    'birmingham_block_3': 13.178169088193988, 'birmingham_block_6': 8.342005752216762,
    'birmingham_block_1': 10.02721669169363, 'cambridge_block_18': 39.98595895231467,
    'cambridge_block_26': 42.35843426980253, 'cambridge_block_33': 38.33041905329609,
    'cambridge_block_10': 34.02419401450328, 'cambridge_block_21': 36.74889242048286,
    'birmingham_block_0': 16.048856444156698, 'cambridge_block_22': 34.080272548771816,
    'cambridge_block_16': 36.817109712105065, 'birmingham_block_12': 4.4762829987220245,
    'birmingham_block_13': 7.38571378212217, 'birmingham_block_11': 7.368852686277198,
    'birmingham_block_7': 9.069972432079426, 'cambridge_block_19': 41.064048426704154,
    'cambridge_block_13': 43.69745461677479, 'cambridge_block_7': 39.464565007249114,
    'cambridge_block_20': 41.84850877729182, 'cambridge_block_6': 35.84253359519473,
    'cambridge_block_15': 37.940351251848824, 'cambridge_block_3': 37.80057158222191,
    'birmingham_block_2': 7.0204973115052995, 'cambridge_block_23': 34.436207572934606,
}
MAP_BOUNDS = {
    "birmingham_block_8": (799.95, 399.91874999999993, 1200.0500000000002, 800.01875),
    "birmingham_block_5": (399.95, 799.9187499999999, 800.05, 1200.01875),
    "cambridge_block_4": (113.3875, 1599.96875, 400.0875, 1802.26875),
    "cambridge_block_32": (1999.95, 1059.1499999999999, 2068.85, 1200.05),
    "cambridge_block_2": (-0.05, 799.9499999999999, 400.05, 1200.05),
    "birmingham_block_10": (799.95, 1199.9125, 1200.0500000000002, 1285.1125),
    "birmingham_block_4": (399.95, 399.91874999999993, 800.05, 800.01875),
    "cambridge_block_12": (799.95, 22.349999999999966, 1200.0500000000002, 400.05),
    "cambridge_block_14": (799.95, 799.9499999999999, 1200.0500000000002, 1200.05),
    "birmingham_block_9": (799.95, 799.9187499999999, 1200.0500000000002, 1200.01875),
    "cambridge_block_25": (1599.95, 512.4499999999999, 1817.3500000000001, 800.05),
    "cambridge_block_9": (399.95, 1199.9499999999998, 800.05, 1600.05),
    "cambridge_block_17": (799.95, 1999.9562500000002, 1200.0500000000002, 2136.95625),
    "cambridge_block_27": (1599.95, 1199.9499999999998, 2000.0500000000002, 1600.05),
    "cambridge_block_8": (399.95, 799.9499999999999, 800.05, 1200.05),
    "cambridge_block_28": (1599.95, 1599.9499999999998, 2000.0500000000002, 1918.05),
    "birmingham_block_3": (399.95, -0.08125000000001137, 800.05, 400.01875),
    "birmingham_block_6": (414.0125, 1199.8999999999999, 800.0125, 1306.8),
    "birmingham_block_1": (15.2, 399.91874999999993, 400.0, 800.01875),
    "cambridge_block_18": (1199.95, 146.35, 1490.0500000000002, 400.05),
    "cambridge_block_26": (1599.95, 799.9499999999999, 2000.0500000000002, 1200.05),
    "cambridge_block_33": (1999.95, 1199.9499999999998, 2152.95, 1600.05),
    "cambridge_block_10": (399.95, 1599.9499999999998, 800.05, 2013.55),
    "cambridge_block_21": (1199.95, 1199.9499999999998, 1600.0500000000002, 1600.05),
    "birmingham_block_0": (256.66875, 55.91874999999999, 400.06875, 400.01875),
    "cambridge_block_22": (1199.95, 1599.9499999999998, 1600.0500000000002, 2000.05),
    "cambridge_block_16": (799.95, 1599.9499999999998, 1200.0500000000002, 2000.05),
    "birmingham_block_12": (1199.95, 799.9187499999999, 1273.25, 1200.01875),
    "birmingham_block_13": (1199.95, 1199.90625, 1273.75, 1261.70625),
    "birmingham_block_11": (1199.95, 620.4187499999999, 1265.55, 800.01875),
    "birmingham_block_7": (799.95, 226.61875, 1119.65, 400.01875),
    "cambridge_block_19": (1199.95, 399.94999999999993, 1600.0500000000002, 800.05),
    "cambridge_block_13": (799.95, 399.94999999999993, 1200.0500000000002, 800.05),
    "cambridge_block_7": (399.95, 399.94999999999993, 800.05, 800.05),
    "cambridge_block_20": (1199.95, 799.9499999999999, 1600.0500000000002, 1200.05),
    "cambridge_block_6": (399.95, -0.05000000000001137, 800.05, 400.05),
    "cambridge_block_15": (799.95, 1199.9499999999998, 1200.0500000000002, 1600.05),
    "cambridge_block_3": (10.95, 1199.9499999999998, 400.05, 1600.05),
    "birmingham_block_2": (-0.05, 799.9499999999999, 400.05, 1099.55),
    "cambridge_block_23": (1199.95, 1999.9906250000001, 1456.3500000000001, 2107.690625),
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


def check_sums(root: Path, sums: dict[str, str] | None = None) -> None:
    sums = read_sums(root / "SHA256SUMS") if sums is None else sums
    bad = [rel for rel, d in sums.items() if not (root / rel).is_file() or sha256(root / rel) != d]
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
    sums = read_sums(HERE / "hf_models.sha256")          # the vision-language models, outside the images
    for rel in sums:
        _, d, f = rel.split("/", 2)
        repo, commit = HF_MODELS[d]
        fetch(f"https://huggingface.co/{repo}/resolve/{commit}/{f}", cache / rel, token)
        link_or_copy(cache / rel, out / "mounts/checkpoints" / rel)
    check_sums(out / "mounts/checkpoints", sums)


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


# ----------------------------------------------------------------------------- episodes

def polygon_area(contour) -> float:
    p = np.asarray(contour + [contour[0]], float)
    return float(abs(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])) / 2)


def landmark_table(objects: dict) -> dict:
    """Named objects (the OSM landmarks) per scene, the largest one per name (official dedup)."""
    out = {}
    for scene, objs in objects.items():
        best = {}
        for o in objs.values():
            if not o["name"]:
                continue
            area = polygon_area(o["contour"])
            if o["name"] not in best or best[o["name"]][0] < area:
                best[o["name"]] = (area, o)
        out[scene] = [{"name": n, "contour": [[round(x, 3), round(y, 3)] for x, y in o["contour"]]}
                      for n, (a, o) in sorted(best.items())]
    return out


def episodes(data: Path, objects: dict) -> dict[str, list]:
    """The official evaluation episodes, per split, with the lookahead teacher's actions."""
    sys.dont_write_bytecode = True                      # keep the task sources free of __pycache__
    sys.path.insert(0, str(HERE / "environment/citynav"))
    from citynav.geometry import Pose, straight_line, teacher_actions
    processed = json.loads((data / "cityrefer/processed_descriptions.json").read_text())
    out = {}
    for split, name in SPLITS.items():
        eps = []
        for t in json.loads((data / f"citynav/citynav_{name}.json").read_text()):
            scene = f"{t['area']}_block_{t['block']}"
            z = GROUND_LEVEL[scene] + ALTITUDE
            poses = []
            for p in t["trajectory"]:
                if len(p) == 6:
                    x, y, _, dx, dy, _ = p
                    yaw = float(np.arctan2(dy, dx))
                else:
                    x, y, _, yaw, _ = p
                poses.append((x, y, z, yaw))
            if t["dist_marker_to_target"] > 30:
                continue
            start = Pose(*poses[0])
            ext = [np.array(p[:3]) for p in poses] + [np.array([*t["marker_positions"][-1][:2], z])]
            interp = [np.array(start[:3])]
            for a, b in zip(ext[:-1], ext[1:]):
                for q in straight_line(a, b):
                    if np.linalg.norm(interp[-1] - q) > 5.0:
                        interp.append(q)
            actions, tposes = teacher_actions(start, interp)
            if len(actions) > 500:
                continue
            obj = objects[scene][str(t["object_ids"][0])]
            d = t["ann_ids"][0]
            pd = processed[scene][str(obj["id"])][d]
            eps.append({
                "scene": scene, "object_id": obj["id"], "desc_id": d,
                "description": obj["descriptions"][d],
                "target": pd["target"], "landmarks": pd["landmarks"], "surroundings": pd["surroundings"],
                "start_pose": [round(v, 4) for v in start],
                "goal": [round(v, 4) for v in obj["position"]],
                "human_trajectory": [[round(v, 3) for v in p] for p in poses],
                "teacher_actions": actions,
                "teacher_trajectory": [[round(v, 3) for v in p] for p in tposes],
            })
        # The package's episode ids are in this order; splits/ records which official episode each one is.
        want = [(r[1], r[2], r[3]) for r in read_split(SPLIT_FILE[split])]
        have = [(e["scene"], str(e["object_id"]), str(e["desc_id"])) for e in eps]
        if have != want:
            sys.exit(f"{split}: the episodes differ from splits/{SPLIT_FILE[split]}.txt "
                     f"({len(have)} built, {len(want)} listed, {sum(a != b for a, b in zip(have, want))} differ)")
        out[split] = eps
        print(f"  {split}: {len(eps)} episodes", flush=True)
    return out


# ----------------------------------------------------------------------------- rasters

def rasterize(job) -> str:
    """One block: rgb.png (mean RGB), height.npy (max Z, -1 without points), meta.json."""
    import cv2
    from plyfile import PlyData
    ply, d, name = job
    if (Path(d) / "meta.json").exists():
        return name
    v = PlyData.read(str(ply))["vertex"].data
    x, y, z = (np.asarray(v[k], np.float64) for k in ("x", "y", "z"))
    rgb = np.stack([np.asarray(v[k], np.float64) for k in ("red", "green", "blue")], 1)
    x_min, y_min, x_max, y_max = MAP_BOUNDS[name]
    ncols, nrows = int(round((x_max - x_min) / RES)), int(round((y_max - y_min) / RES))
    col = np.floor((x - x_min) / RES).astype(np.int64)
    row = np.floor((y_max - y) / RES).astype(np.int64)
    inside = (col >= 0) & (col < ncols) & (row >= 0) & (row < nrows)
    flat = row[inside] * ncols + col[inside]
    n = nrows * ncols
    count = np.bincount(flat, minlength=n)
    zmax = np.full(n, -np.inf)
    np.maximum.at(zmax, flat, z[inside])
    height = np.where(count > 0, zmax, -1.0).reshape(nrows, ncols).astype(np.float32)
    img = np.zeros((n, 3), np.uint8)
    for c in range(3):
        s = np.bincount(flat, weights=rgb[inside, c], minlength=n)
        img[:, c] = np.where(count > 0, s / np.maximum(count, 1), 0).astype(np.uint8)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "rgb.png"), cv2.cvtColor(img.reshape(nrows, ncols, 3), cv2.COLOR_RGB2BGR))
    np.save(d / "height.npy", height)
    (d / "meta.json").write_text(json.dumps({"name": name, "bounds": list(MAP_BOUNDS[name]),
                                             "ground_level": GROUND_LEVEL[name], "resolution": RES}))
    return name


# ----------------------------------------------------------------------------- sets

def gsam_split(npz_path: Path, scenes: set[str]) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(npz_path)
    out = defaultdict(dict)
    for key in z.files:
        for s in scenes:
            if key.startswith(s.lower() + "-"):
                out[s][key[len(s) + 1:]] = z[key][0] if z[key].ndim == 3 else z[key]
                break
    return out


def sets(out: Path, splits: dict, rasters: Path, data: Path, objects: dict, landmarks: dict) -> None:
    gsam = gsam_split(data / "gsam/full_scan_(100, 240, 410).npz", {e["scene"] for eps in splits.values() for e in eps})
    where = {"train": (out / "environment/data/train", out / "environment/data/train"),
             "val": (out / "environment/evaluator/val/inputs", out / "environment/evaluator/val/labels"),
             "test": (out / "tests/heldout/inputs", out / "tests/heldout/labels")}
    for split, eps in splits.items():
        real = sorted({e["scene"] for e in eps})
        names = {s: s for s in real} if split == "train" else {s: f"{split}_scene_{k + 1}" for k, s in enumerate(real)}
        root, lab = where[split]
        root.mkdir(parents=True, exist_ok=True)
        lab.mkdir(parents=True, exist_ok=True)
        info = {}
        for s in real:
            meta = json.loads((rasters / s / "meta.json").read_text())
            info[names[s]] = {"bounds": meta["bounds"], "ground_level": meta["ground_level"], "landmarks": landmarks.get(s, [])}
            d = lab / "scenes" / names[s]
            d.mkdir(parents=True, exist_ok=True)
            for f in ("rgb.png", "height.npy"):
                shutil.copyfile(rasters / s / f, d / f)
            meta["name"] = names[s]
            (d / "meta.json").write_text(json.dumps(meta))
            if split == "train":
                keep = gsam.get(s, {})
            else:
                phrases = {p.replace("/", " ").lower() for e in eps if e["scene"] == s for p in [e["target"], *e["surroundings"]]}
                keep = {k: v for k, v in gsam.get(s, {}).items() if k in phrases}
            np.savez_compressed(d / "gsam.npz", **keep)
        full = []
        for k, e in enumerate(eps):
            r = dict(e, episode_id=f"{split}_{k + 1:05d}" if split == "train" else f"e{k + 1:05d}", scene=names[e["scene"]])
            if split != "train":
                for key in ("human_trajectory", "teacher_actions", "teacher_trajectory", "object_id", "desc_id"):
                    r.pop(key)
            full.append(r)
        (lab / "episodes.json").write_text(json.dumps(full))
        (lab / "scenes.json").write_text(json.dumps(info))
        if split != "train":
            (root / "episodes.json").write_text(json.dumps([{k: r[k] for k in PUBLIC} for r in full]))
            (root / "scenes.json").write_text(json.dumps(info))
        print(f"  {split}: {len(full)} episodes, {len(real)} scenes", flush=True)
    train_scenes = {e["scene"] for e in splits["train"]}
    (out / "environment/data/train/objects.json").write_text(
        json.dumps({s: o for s, o in objects.items() if s in train_scenes}))


def data(out: Path, citynav: Path, sensaturban: Path, rasters: Path, workers: int) -> None:
    d = citynav / "data"
    bad = [f for f, h in CITYNAV_FILES.items() if not (d / f).is_file() or sha256(d / f) != h]
    if bad:
        sys.exit(f"{d}: {len(bad)} CityNav files missing or with another SHA-256 ({bad}); see --help")
    objects = json.loads((d / "cityrefer/objects.json").read_text())
    splits = episodes(d, objects)
    blocks = sorted({e["scene"] for eps in splits.values() for e in eps})
    plys = {p.stem: p for p in sensaturban.rglob("*.ply")}
    missing = [b for b in blocks if b not in plys]
    if missing:
        sys.exit(f"{len(missing)} SensatUrban blocks not found under {sensaturban}: {missing}")
    with ProcessPoolExecutor(workers) as ex:
        for name in ex.map(rasterize, [(plys[b], str(rasters / b), b) for b in blocks]):
            print(f"  raster {name}", flush=True)
    sets(out, splits, rasters, d, objects, landmark_table(objects))
    os.chmod(out / "environment/evaluator/val/labels", 0o700)
    os.chmod(out / "tests/heldout/labels", 0o700)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--citynav", required=True, type=Path, help="CityNav repository with data/ unpacked")
    ap.add_argument("--sensaturban", required=True, type=Path, help="directory with the SensatUrban .ply files")
    ap.add_argument("--out", required=True, type=Path, help="task directory to create")
    ap.add_argument("--cache", type=Path, help="where downloads and rasters are kept (default: <out>.downloads)")
    ap.add_argument("--workers", type=int, default=2, help="blocks rasterized in parallel (up to about 16 GB of memory each)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token (DINOv3 is gated)")
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists already")
    cache = args.cache or args.out.with_name(args.out.name + ".downloads")
    os.umask(0o022)
    args.out.mkdir(parents=True)
    print("== task files", flush=True)
    copy_skeleton(args.out)
    fill_compose(args.out)
    print("== data", flush=True)
    data(args.out, args.citynav, args.sensaturban, cache / "rasters", args.workers)
    print("== checkpoints", flush=True)
    checkpoints(args.out, cache, args.hf_token)
    print("== reference code", flush=True)
    reference(args.out, cache)
    for p in ("environment/methods/main/run.sh", "environment/methods/main/train.sh", "environment/tools/selfcheck",
              "tests/test.sh", "solution/solve.sh"):
        os.chmod(args.out / p, 0o755)
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
