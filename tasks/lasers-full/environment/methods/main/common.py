"""Shared pieces of the starter: the box prompt, parsing the model's boxes, loading the models."""

import re

import torch
from PIL import Image

QWEN = "/opt/checkpoints/hf/Qwen3-VL-8B-Instruct"
SAM = "/opt/checkpoints/hf/sam2.1-hiera-base-plus"
MAX_SIDE = 768          # images are shown to the language model at most this large
PROMPT = ("Find what the following text refers to in this remote sensing image. For each kind of target it asks "
          "for, in the order the text asks for them, output the bounding box of every instance as JSON: "
          "[{{\"label\": \"<kind of target>\", \"bbox_2d\": [x1, y1, x2, y2]}}, ...], with coordinates "
          "from 0 to 1000 relative to the image width and height.\nText: {query}")
MAX_BOXES = 20


def load_image(path) -> Image.Image:
    return Image.open(path).convert("RGB")


def shrink(image: Image.Image) -> Image.Image:
    small = image.copy()
    small.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    return small


def chat(image: Image.Image, query: str) -> list:
    return [{"role": "user", "content": [{"type": "image", "image": shrink(image)},
                                         {"type": "text", "text": PROMPT.format(query=query)}]}]


_OBJ = re.compile(r"\{[^{}]*\}")
_BOX = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
_LABEL = re.compile(r"\"label\"\s*:\s*\"([^\"]*)\"")


def text_to_groups(text: str, width: int, height: int) -> list[list[list[float]]]:
    """The boxes of a model answer, grouped by label in the order the labels first appear, in pixels.

    Anything that is not a box of four numbers is skipped; boxes without a label form one group.
    """
    groups: dict[str, list[list[float]]] = {}
    n = 0
    for obj in _OBJ.finditer(text):
        box = _BOX.search(obj.group(0))
        if not box or n >= MAX_BOXES:
            continue
        label = _LABEL.search(obj.group(0))
        x1, y1, x2, y2 = (float(v) for v in box.groups())
        x1, x2 = sorted((x1 * width / 1000, x2 * width / 1000))
        y1, y2 = sorted((y1 * height / 1000, y2 * height / 1000))
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            key = label.group(1).strip().lower() if label else ""
            groups.setdefault(key, []).append([max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)])
            n += 1
    return list(groups.values())


def load_qwen(device: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(QWEN)
    model = AutoModelForImageTextToText.from_pretrained(QWEN, dtype=torch.bfloat16, device_map=device)
    return processor, model
