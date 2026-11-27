"""Write the ordered masks of every query: <id>_1.png, <id>_2.png, ... one per kind of target.

Qwen3-VL-8B, as it is, writes labelled boxes; the boxes are grouped by label in the order the
labels first appear; SAM 2.1 turns each box into a mask and the masks of a group are merged.
A query without any box gets one empty mask.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

from common import SAM, chat, load_image, load_qwen, text_to_groups


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="folder holding queries.json and images/")
    ap.add_argument("--output", required=True, help="folder to write <query id>_<k>.png into")
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries (for a quick look)")
    ap.add_argument("--shards", type=int, default=1, help="with --shard K: do the K-th of N parts (run.sh: one per GPU)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    processor, qwen = load_qwen(args.device)
    qwen.eval()
    sam_processor = Sam2Processor.from_pretrained(SAM)
    sam = Sam2Model.from_pretrained(SAM).to(args.device).eval()

    root = Path(args.input)
    queries = json.loads((root / "queries.json").read_text())
    if args.limit:
        queries = queries[: args.limit]
    queries = queries[args.shard::args.shards]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_empty = 0
    for n, q in enumerate(queries, 1):
        image = load_image(root / "images" / q["image"])
        width, height = image.size
        inputs = processor.apply_chat_template(chat(image, q["query"]), tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(args.device)
        generated = qwen.generate(**inputs, max_new_tokens=512, do_sample=False)
        text = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        groups = text_to_groups(text, width, height)
        masks = []
        for boxes in groups:
            sam_inputs = sam_processor(images=image, input_boxes=[boxes], return_tensors="pt").to(args.device)
            outputs = sam(**sam_inputs, multimask_output=False)
            m = sam_processor.post_process_masks(outputs.pred_masks.cpu(), sam_inputs["original_sizes"])[0]
            masks.append(m.reshape(-1, height, width).numpy().astype(bool).any(axis=0))
        if not masks:
            masks = [np.zeros((height, width), dtype=bool)]
            n_empty += 1
        for k, mask in enumerate(masks, 1):
            Image.fromarray(mask.astype(np.uint8)).save(out_dir / f"{q['id']}_{k}.png")
        if n % 100 == 0:
            print(f"{n}/{len(queries)} ({n_empty} without a box)", flush=True)
    print(f"wrote the masks of {len(queries)} queries to {out_dir} ({n_empty} without a box)", flush=True)


if __name__ == "__main__":
    main()
