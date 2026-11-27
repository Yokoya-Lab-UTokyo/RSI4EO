"""Build this LRS-GRO task from the official dataset and the official model weights.

    python build.py --raw RAW --out OUT [--download]

RAW holds the LRS-GRO release (Hugging Face `HappyBug/LRS-GRO`, about 72 GB): `data/*.jsonl`
(the `sft`, `rl` and `test` question files) and the image archive split in 14 parts,
`images.tar.part-aa` ... `images.tar.part-an`. With --download these are fetched first.

OUT becomes a complete task directory: a copy of this directory, with the data written under
OUT/shared/ and the model under OUT/models/. Unlike the other tasks, the data and the model
(17 GB) are not copied into the images: the compose files bind them read-only from the host, and
build.py writes their absolute paths into OUT's compose files (the copies in this directory keep
the ${LRSGRO_DATA} and ${LRSGRO_MODELS} variables). Run `harbor run --path OUT` afterwards.

    shared/train/            images/, questions.json, answers.json (the labelled questions only)
    shared/val/inputs/       images/, questions.json        (self-check service only)
    shared/val/labels/       answers.json                   (self-check service only)
    shared/heldout/inputs/   images/, questions.json        (grader only)
    shared/heldout/labels/   answers.json                   (grader only)

The questions of each part are listed in splits/ (one question id per line):

    labelled.txt     training questions given with their answers
    unlabelled.txt   training questions given without (empty when every one is answered)
    val.txt          hidden validation questions: a quarter of the images of the official
                     training files, drawn separately from `sft` and `rl`
    test.txt         hidden test questions: the official test file

Needs Python 3.9+ and huggingface_hub.
"""

import argparse
import io
import json
import os
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_FILES = ("sft-00000-of-00001.jsonl.jsonl", "rl-00000-of-00001.jsonl")
TEST_FILE = "test-00000-of-00001.jsonl.jsonl"
PARTS = [f"images.tar.part-a{c}" for c in "abcdefghijklmn"]
MODEL = ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
DATA_VAR = "${LRSGRO_DATA:?run build.py, or set LRSGRO_DATA to the shared/ directory build.py writes}"
MODELS_VAR = "${LRSGRO_MODELS:?run build.py, or set LRSGRO_MODELS to the directory holding Qwen3-VL-8B-Instruct/}"


class Parts(io.RawIOBase):
    """The split archive read as one stream."""

    def __init__(self, paths):
        self.paths, self.f = list(paths), None

    def readable(self):
        return True

    def readinto(self, buf):
        while True:
            if self.f is None:
                if not self.paths:
                    return 0
                self.f = open(self.paths.pop(0), "rb")
            n = self.f.readinto(buf)
            if n:
                return n
            self.f.close()
            self.f = None


def download_raw(raw: Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download("HappyBug/LRS-GRO", repo_type="dataset", local_dir=raw, max_workers=8,
                      allow_patterns=["data/*.jsonl", "images.tar.part-*"])


def unpack_images(raw: Path, dst: Path) -> None:
    """The archive holds image/<name>; unpacked into dst/<name>."""
    missing = [p for p in PARTS if not (raw / p).exists()]
    if missing:
        raise SystemExit(f"image archive parts missing under {raw}: {missing}")
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BufferedReader(Parts(raw / p for p in PARTS), 1 << 22), mode="r|") as t:
        for m in t:
            if m.isfile() and m.name.startswith("image/") and "/" not in m.name[6:]:
                out = dst / m.name[6:]
                with open(out, "wb") as f:
                    shutil.copyfileobj(t.extractfile(m), f, 1 << 22)
                out.chmod(0o644)


def load(raw: Path, name: str) -> list:
    return [json.loads(line) for line in open(raw / "data" / name, encoding="utf-8") if line.strip()]


def answer(r: dict) -> dict:
    a = {"answer": r["ground_truth"], "level": r["type"], "category": r["category"], "bbox": r.get("bbox")}
    for k in ("label", "stage_1_reasoning", "stage_2_reasoning"):
        if r.get(k):
            a[k] = r[k]
    return a


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=0), encoding="utf-8")
    path.chmod(0o644)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def write_set(rows: list, inputs: Path, labels: Path, answered: set, images: Path) -> None:
    write_json(inputs / "questions.json", [{"id": r["question_id"], "image": r["image_name"], "question": r["question"]}
                                           for r in rows])
    write_json(labels / "answers.json", {r["question_id"]: answer(r) for r in rows if r["question_id"] in answered})
    for name in sorted({r["image_name"] for r in rows}):
        link(images / name, inputs / "images" / name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="official LRS-GRO files (see above)")
    ap.add_argument("--out", type=Path, required=True, help="new task directory to write")
    ap.add_argument("--download", action="store_true", help="download the LRS-GRO files into --raw first")
    a = ap.parse_args()
    os.umask(0o022)
    raw, out = a.raw.resolve(), a.out.resolve()
    if a.download:
        download_raw(raw)
    split = {k: (HERE / "splits" / f"{k}.txt").read_text().split() for k in ("labelled", "unlabelled", "val", "test")}
    train = [r for f in TRAIN_FILES for r in load(raw, f)]
    test = load(raw, TEST_FILE)
    ids = {"train": set(split["labelled"]) | set(split["unlabelled"]), "val": set(split["val"]), "test": set(split["test"])}
    rows = {"train": [r for r in train if r["question_id"] in ids["train"]],
            "val": [r for r in train if r["question_id"] in ids["val"]],
            "test": [r for r in test if r["question_id"] in ids["test"]]}
    for part in rows:
        if len(rows[part]) != len(ids[part]):
            raise SystemExit(f"{part}: {len(ids[part])} questions listed, {len(rows[part])} found in {raw / 'data'}")

    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    shutil.copytree(HERE, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    images = out / ".images"
    unpack_images(raw, images)
    shared = out / "shared"
    write_set(rows["train"], shared / "train", shared / "train", set(split["labelled"]), images)
    write_set(rows["val"], shared / "val" / "inputs", shared / "val" / "labels", ids["val"], images)
    write_set(rows["test"], shared / "heldout" / "inputs", shared / "heldout" / "labels", ids["test"], images)
    shutil.rmtree(images)
    (out / "SELECTION.txt").write_text("\n".join(sorted(split["labelled"])) + "\n"
                                      if split["unlabelled"] else "all training questions are answered\n")

    from huggingface_hub import snapshot_download
    models = out / "models"
    snapshot_download(MODEL[0], revision=MODEL[1], local_dir=models / MODEL[0].split("/")[1], max_workers=8)
    for rel in ("environment/docker-compose.yaml", "tests/docker-compose.yaml"):
        p = out / rel
        p.write_text(p.read_text().replace(DATA_VAR, str(shared)).replace(MODELS_VAR, str(models)))
    for part in rows:
        print(f"{part}: {len(rows[part])} questions on {len({r['image_name'] for r in rows[part]})} images")
    import subprocess, sys as _sys
    if subprocess.run([_sys.executable, str(out / "check_common.py")]).returncode:
        raise SystemExit("check_common.py found files that differ between the images")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
