"""Answer every question of <input>/questions.json with Qwen3-VL-8B looking at the whole image
shrunk to at most 1024 pixels a side. No zooming, no cropping, no examples: a plain baseline.

Writes <output>/answers.json: {question id: answer}. With --shards N --shard K it answers the
K-th of N parts of the questions (split by image) and writes answers.K.json instead; run.sh
starts one such process per GPU and merge.py joins their files.
"""

import argparse
import json
import zlib
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "/opt/checkpoints/hf/Qwen3-VL-8B-Instruct"
MAX_SIDE = 1024
PROMPT = ("This is a remote sensing image. Answer the question with a single word or a short phrase, "
          "without any explanation.\nQuestion: {question}")

Image.MAX_IMAGE_PIXELS = None       # the images are up to about 18,000 pixels on a side


def load_small(path: Path) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    return im


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder holding questions.json and images/")
    ap.add_argument("--output", required=True, help="folder to write answers.json into")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="answer only the first N questions (for a quick look)")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0").eval()

    root = Path(args.input)
    questions = json.loads((root / "questions.json").read_text())
    if args.limit:
        questions = questions[: args.limit]
    if args.shards > 1:                                 # all questions of an image go to the same part
        questions = [q for q in questions if zlib.crc32(q["image"].encode()) % args.shards == args.shard]
    questions.sort(key=lambda q: q["image"])            # questions on one image are answered together
    out_name = "answers.json" if args.shards == 1 else f"answers.{args.shard}.json"
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    answers, cache = {}, {}
    for start in range(0, len(questions), args.batch_size):
        batch = questions[start:start + args.batch_size]
        chats = []
        for q in batch:
            if q["image"] not in cache:
                cache = {q["image"]: load_small(root / "images" / q["image"])}     # keep one image in memory
            chats.append([{"role": "user", "content": [
                {"type": "image", "image": cache[q["image"]]},
                {"type": "text", "text": PROMPT.format(question=q["question"])}]}])
        inputs = processor.apply_chat_template(chats, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt", padding=True).to(model.device)
        generated = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        texts = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for q, text in zip(batch, texts):
            answers[q["id"]] = text.strip().strip(".").strip()
        if (start // args.batch_size) % 20 == 0:
            print(f"{start + len(batch)}/{len(questions)}", flush=True)
            (out_dir / out_name).write_text(json.dumps(answers, ensure_ascii=False))   # partial results survive a timeout
    (out_dir / out_name).write_text(json.dumps(answers, ensure_ascii=False))
    print(f"wrote {len(answers)} answers to {out_dir / out_name}", flush=True)


if __name__ == "__main__":
    main()
