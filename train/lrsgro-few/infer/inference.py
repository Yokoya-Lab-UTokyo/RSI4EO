"""Frozen-model inference, spatial zooming, and textual in-context examples.

Example selection uses fixed lexical overlap and cosine similarity of frozen model features. Nothing is fitted.
Each question is processed independently; only decoded image pixels are reused.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
MODEL = '/opt/checkpoints/hf/Qwen3-VL-8B-Instruct'
Image.MAX_IMAGE_PIXELS = None
BASE_PROMPT = (
    "This is a remote sensing image. Answer the question with a single word or a short phrase, "
    "without any explanation.\nQuestion: {question}"
)
ANSWER_RULES = """Answer the remote-sensing question using the image. Give only the answer, as a short word or phrase.
If the question offers alternatives, select the correct alternative using its wording.
For a yes/no question, answer only yes or no. For a count, answer with a single integer.
For a color, give the color only; preserve a relevant shade such as light gray or dark green.
Do not include an explanation, a full sentence, or a list of alternative answers."""
PRECISE_RULES = """Answer the aerial-image question accurately in a concise, complete phrase.
Use the terminology of the reference examples when it expresses the same visual finding. Preserve meaningful qualifiers in object names and functions; do not shorten a complete category name to a vague word.
If alternatives are offered in the question, copy the correct alternative exactly, including its descriptive words. For a yes/no question return yes or no. When asked for a season, name the season. For a count, give an integer.
A function is an activity or purpose, not just the name of a place. A question about nearby features asks what physically occupies that location.
Do not hedge or list alternatives. Do not add details not requested by the question."""
LOCATE_PROMPT = """Find the particular object or region needed to answer this question about an aerial image.
Question: {question}
Inspect the image carefully, following the position words in the question. Return a bounding box around the target object or region. For a question about surroundings, locate the reference object. For counting within an area, enclose the whole area to be counted. If the question concerns the whole scene, use [0, 0, 1000, 1000].
Coordinates are normalized: x and y each run from 0 to 1000 across the complete image, from top-left to bottom-right.
Return ONLY JSON: {{"box": [x1, y1, x2, y2]}}"""

def clean_answer(text):
    text = text.strip()
    scalar = re.search(r'"answer"\s*:\s*(-?\d+(?:\.\d+)?|true|false)(?=\s*[,}\n])', text)
    if scalar:
        value = json.loads(scalar.group(1))
        if isinstance(value, bool):
            return "yes" if value else "no"
        return str(int(value)) if int(value) == value else str(value)
    match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.S)
    if match:
        try:
            return json.loads('"' + match.group(1) + '"').strip().rstrip(".")
        except ValueError:
            pass
    if re.search(r"(?:final )?answer\s*:", text, re.I):
        text = re.split(r"(?:final )?answer\s*:", text, flags=re.I)[-1].strip()
    text = re.sub(r"^\s*(?:answer|final answer)\s*:\s*", "", text, flags=re.I)
    text = text.strip().strip('"').strip().strip(".").strip()
    return text

def resized(im, side, min_side=0, resample=Image.Resampling.LANCZOS):
    out = im.copy()
    if min_side and max(out.size) < min_side:
        scale = min(min_side, side) / max(out.size)
        out = out.resize((max(1, round(out.width * scale)), max(1, round(out.height * scale))), resample)
    else:
        out.thumbnail((side, side), resample)
    return out

def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")

def parse_box(text):
    for match in re.finditer(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text):
        a, b, c, d = [max(0., min(1000., float(v))) for v in match.groups()]
        x1, x2 = sorted([a, c]); y1, y2 = sorted([b, d])
        if x2 - x1 > 1 and y2 - y1 > 1:
            return [x1, y1, x2, y2]
    return [0., 0., 1000., 1000.]

def crop_box(im, box, expand=1.8, min_fraction=0.08, actual_aspect=False):
    w, h = im.size
    x1, y1, x2, y2 = [v / 1000.0 for v in box]
    cx, cy = ((x1 + x2) * w / 2.0, (y1 + y2) * h / 2.0)
    cw = max((x2 - x1) * w * expand, min_fraction * w, 96.0)
    ch = max((y2 - y1) * h * expand, min_fraction * h, 96.0)
    if actual_aspect:
        cw, ch = (max(cw, min(ch, h) / 2.5), max(ch, min(cw, w) / 2.5))
    else:
        cw, ch = (max(cw, ch / 2.5), max(ch, cw / 2.5))
    rect = (max(0, math.floor(cx - cw / 2)), max(0, math.floor(cy - ch / 2)), min(w, math.ceil(cx + cw / 2)), min(h, math.ceil(cy + ch / 2)))
    return (im.crop(rect), rect)

def question_kind(question):
    q = question.lower()
    if "season" in q or re.search(r"winter,? summer|winter, summer|summer, or autumn", q):
        return "season"
    if re.search(r"urban or rural|urban or industrial", q):
        return "urban"
    if re.search(r"urban or rural|urban or industrial|primarily (?:land|water)-based|main type of area|predominant type of area|main type of scene|scene type", q):
        return "scene"
    if re.search(r"how many|number of", q):
        return "count"
    if re.search(r"color|colour|shade of", q):
        return "color"
    if re.search(r"what is located|what lies|what can be seen|what is (?:directly |immediately )?(?:above|below|behind|next|adjacent)|what surrounds", q):
        return "context"
    if re.search(r"function|purpose|used for|serve|used primarily", q):
        return "function"
    if re.search(r"what type|what kind|what types|what kinds", q):
        return "category"
    if re.search(r"shape|straight or curved|flat or|narrow or|wide or|rectangular or|oval or", q):
        return "shape"
    if re.search(r"material|surface|made of|metal|concrete|wooden|asphalt", q):
        return "material"
    return "other"

def is_global(question):
    q = question.lower()
    kind = question_kind(q)
    if kind == "context":
        return False
    if re.search(r"top|bottom|left|right|largest|smallest|central|north|south|east|west|upper|lower", q) and kind not in ("season", "scene", "urban"):
        return False
    return kind in ("season", "scene", "urban") or bool(re.search(
        r"(?:in (?:this |the )?(?:image|scene)|through (?:the |this )?(?:image|scene))\??$|facilities shown|area shown in|based on the vegetation and", q))

class Examples:

    def __init__(self, n=0):
        self.n = n
        self.items = []
        if n:
            root = Path('/app/data/train')
            refs = json.loads((root / 'answers.json').read_text())
            questions = json.loads((root / 'questions.json').read_text())
            for q in questions:
                if q['id'] in refs:
                    self.items.append(dict(q, answer=refs[q['id']]['answer'], tokens=self.tokens(q['question']), kind=question_kind(q['question']), reference=refs[q['id']]))
        self.image_cache = {}
        self.embeddings = None

    def prepare_embeddings(self, engine):
        if self.embeddings is not None:
            return
        all_embeddings = []
        for start in range(0, len(self.items), 16):
            views = []
            for ex in self.items[start:start + 16]:
                im = open_rgb(Path('/app/data/train/images') / ex['image'])
                views.append(resized(im, 384, 0))
            all_embeddings.append(engine.embed_images(views))
        self.embeddings = torch.cat(all_embeddings) if all_embeddings else None

    @staticmethod
    def tokens(text):
        stop = {"the", "a", "an", "is", "are", "of", "in", "on", "to", "or", "and", "this", "that", "image", "appear", "does", "what", "it", "its", "be", "with", "for", "there"}
        return set(re.findall(r"[a-z]+", text.lower())) - stop

    def select(self, question, exclude_image=None, query_embedding=None):
        if not self.n:
            return []
        ts = self.tokens(question)
        kind = question_kind(question)
        ranked = []
        for index, ex in enumerate(self.items):
            if exclude_image is not None and ex['image'] == exclude_image:
                continue
            overlap = len(ts & ex['tokens']) / max(1, len(ts | ex['tokens']))
            score = overlap + 0.4 * (kind == ex['kind'])
            if query_embedding is not None and self.embeddings is not None:
                score += 2.0 * float(torch.dot(query_embedding, self.embeddings[index]))
            ranked.append((score, ex))
        ranked.sort(key=lambda x: -x[0])
        return [ex for _, ex in ranked[:self.n]]

    def prompt(self, question, exclude_image=None, query_embedding=None):
        selected = self.select(question, exclude_image, query_embedding)
        if not selected:
            return ""
        return "\nExamples from other images, showing the expected answer style (their visual content may differ):\n" + "\n".join(
            "Question: " + ex["question"].strip() + "\nAnswer: " + ex["answer"] for ex in selected) + "\n"

    def visual_messages(self, question, exclude_image=None, side=384, count=2, query_embedding=None):
        messages = []
        for ex in self.select(question, exclude_image, query_embedding)[:count]:
            key = (ex["id"], side)
            if key not in self.image_cache:
                im = open_rgb(Path('/app/data/train/images') / ex["image"])
                overview = resized(im, side)
                bbox = ex['reference'].get('bbox')
                crop = None
                if bbox and len(bbox) == 4:
                    w, h = im.size
                    scale = max(w, h) / 1024.
                    a, b, c, d = bbox
                    norm = [min(a, c) * scale / w * 1000, min(b, d) * scale / h * 1000,
                            max(a, c) * scale / w * 1000, max(b, d) * scale / h * 1000]
                    norm = [max(0, min(1000, v)) for v in norm]
                    if norm[2] > norm[0] and norm[3] > norm[1]:
                        crop = resized(crop_box(im, norm, 1.8)[0], side)
                self.image_cache[key] = (overview, crop)
            overview, crop = self.image_cache[key]
            content = [{"type": "text", "text": "Example on a DIFFERENT image. Complete image:"},
                       {"type": "image", "image": overview}]
            if crop is not None:
                content.extend([{"type": "text", "text": "Detail of its annotated target region:"},
                                {"type": "image", "image": crop}])
            content.append({"type": "text", "text": "Question: " + ex["question"] + "\nAnswer briefly."})
            messages.extend([{"role": "user", "content": content},
                             {"role": "assistant", "content": ex["answer"]}])
        return messages

class Engine:

    def __init__(self, cfg):
        self.cfg = cfg
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.processor.tokenizer.padding_side = 'left'
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa').eval()
        self.examples = Examples(cfg.get('examples', 0))

    @torch.inference_mode()
    def embed_images(self, images):
        """Mean-pool frozen model features for runtime training-example retrieval."""
        inputs = self.processor.image_processor(images=images, return_tensors="pt").to(self.model.device)
        outputs = self.model.get_image_features(**inputs, return_dict=True)
        pooled = []
        for i in range(len(images)):
            features = [outputs.pooler_output[i].float().mean(0)]
            features.extend(layer[i].float().mean(0) for layer in outputs.deepstack_features)
            pooled.append(torch.cat(features))
        return torch.nn.functional.normalize(torch.stack(pooled), dim=-1).cpu()

    @torch.inference_mode()
    def generate(self, chats, max_tokens=32, do_sample=False, temperature=0.7, num_beams=1):
        batch_limit = self.cfg.get('generation_batch_size', len(chats))
        if len(chats) > batch_limit:
            return [text for start in range(0,len(chats),batch_limit)
                    for text in self.generate(chats[start:start+batch_limit],max_tokens,do_sample,temperature,num_beams)]
        inputs = self.processor.apply_chat_template(
            chats, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"padding": True}).to(self.model.device)
        kwargs = {"max_new_tokens": max_tokens, "do_sample": do_sample, "use_cache": True}
        if num_beams > 1:
            kwargs.update(num_beams=num_beams, early_stopping=True)
        if do_sample:
            kwargs.update(temperature=temperature, top_p=0.9)
        outputs = self.model.generate(**inputs, **kwargs)
        texts = self.processor.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return [x.strip() for x in texts]

    def answer_prompt(self, q, exclude_image=None, query_embedding=None):
        if self.cfg.get('plain_prompt', False):
            return BASE_PROMPT.format(question=q)
        rules = PRECISE_RULES if self.cfg.get('prompt_style') == 'precise' else ANSWER_RULES
        examples = self.examples.prompt(q, exclude_image, query_embedding)
        prompt = examples + '\n' + rules + '\nQuestion: ' + q if self.cfg.get('prompt_style') == 'precise' else rules + examples + '\nQuestion: ' + q
        if self.cfg.get('reasoning', False):
            prompt += '\nFirst examine the relevant visual evidence and resolve the question. Keep this reasoning brief. Then give the precise short answer. Return JSON with keys "evidence" (brief visual reasoning) and "answer" (only the answer word or phrase).'
        else:
            prompt += '\nAnswer:'
        return prompt

    @staticmethod
    def chat(images, prompt, labels=None):
        content = []
        for i, im in enumerate(images):
            if labels:
                content.append({"type": "text", "text": labels[i]})
            content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}]

    def predict_batch(self, questions, images, evaluation=False):
        cfg = self.cfg
        if cfg.get('routes'):
            groups = {}
            for i, q in enumerate(questions):
                kind = question_kind(q['question'])
                if 'local_count' in cfg['routes'] and kind == 'count' and (not is_global(q['question'])):
                    key = 'local_count'
                elif 'open' in cfg['routes'] and q['question'].strip().lower().startswith('what') and (kind in ('context', 'category', 'function')):
                    key = 'open'
                else:
                    key = kind if kind in cfg['routes'] else 'default'
                groups.setdefault(key, []).append(i)
            all_answers, all_diagnostics = ([None] * len(questions), [None] * len(questions))
            original_n = self.examples.n
            try:
                for key, indices in groups.items():
                    self.cfg = {k: v for k, v in cfg.items() if k != 'routes'}
                    self.cfg.update(cfg['routes'].get(key, {}))
                    self.examples.n = self.cfg.get('examples', original_n)
                    answers, diagnostics = self.predict_batch([questions[i] for i in indices], [images[i] for i in indices], evaluation)
                    for i, answer, diag in zip(indices, answers, diagnostics):
                        all_answers[i], all_diagnostics[i] = (answer, diag)
            finally:
                self.cfg = cfg
                self.examples.n = original_n
            return (all_answers, all_diagnostics)
        mode = cfg.get('mode', 'direct')
        if mode == 'ensemble':
            predictions, details = ([], [])
            original_n = self.examples.n
            try:
                for member in cfg['members']:
                    self.cfg = dict(member)
                    self.examples.n = member.get('examples', original_n)
                    pred, detail = self.predict_batch(questions, images, evaluation)
                    predictions.append(pred)
                    details.append(detail)
            finally:
                self.cfg = cfg
                self.examples.n = original_n
            return self.adjudicate(questions, images, predictions, details, evaluation)
        overview_size = cfg.get('overview_size', 1536)
        overviews = [resized(im, overview_size, resample=Image.Resampling.BICUBIC if cfg.get('plain_prompt', False) else Image.Resampling.LANCZOS) for im in images]
        embeddings = [None] * len(questions)
        if cfg.get('visual_retrieval', False):
            self.examples.prepare_embeddings(self)
            embeddings = self.embed_images([resized(im, 384) for im in images])
        diagnostics = [{} for q in questions]
        if mode == 'direct':
            chats = [self.chat([im], self.answer_prompt(q['question'], q['image'] if evaluation else None, emb)) for q, im, emb in zip(questions, overviews, embeddings)]
        else:
            indices = [i for i, q in enumerate(questions) if not is_global(q['question'])]
            boxes = [[0, 0, 1000, 1000] for q in questions]
            if indices:
                loc_prompts = [LOCATE_PROMPT.format(question=questions[i]['question']) for i in indices]
                if cfg.get('locate_reasoning', False):
                    loc_prompts = [p.replace('Return ONLY JSON: {"box": [x1, y1, x2, y2]}', 'Briefly describe how you distinguish the target from similar objects and locate it. Then return JSON: {"box": [x1, y1, x2, y2]}') for p in loc_prompts]
                loc_chats = [self.chat([overviews[i]], p) for i, p in zip(indices, loc_prompts)]
                located = self.generate(loc_chats, max_tokens=224 if cfg.get('locate_reasoning', False) else 96)
                for i, loc in zip(indices, located):
                    boxes[i] = parse_box(loc)
                    diagnostics[i]['localization'] = loc
            chats = []
            for i, (q, im, box) in enumerate(zip(questions, images, boxes)):
                prompt = self.answer_prompt(q['question'], q['image'] if evaluation else None, embeddings[i])
                if i in indices:
                    context = question_kind(q['question']) == 'context'
                    expand = cfg.get('context_expand', 3.0) if context else cfg.get('crop_expand', 1.8)
                    crop, rect = crop_box(im, box, expand, cfg.get('crop_min_fraction', 0.08), False)
                    diagnostics[i].update(box=box, crop_rect=rect)
                    views = [resized(im, cfg.get('answer_size', 1024)), resized(crop, cfg.get('crop_size', 1280), cfg.get('crop_min_side', 0))]
                    labels = ['Complete image, for orientation:', 'Enlarged crop around the likely target; check it against the complete image:']
                    chats.append(self.chat(views, prompt, labels))
                else:
                    chats.append(self.chat([overviews[i]], prompt))
        if cfg.get('visual_examples', 0):
            chats = [self.examples.visual_messages(q['question'], q['image'] if evaluation else None, cfg.get('example_size', 384), cfg['visual_examples'], emb) + chat for q, chat, emb in zip(questions, chats, embeddings)]
        answers = self.generate(chats, max_tokens=cfg.get('max_new_tokens', 32), num_beams=1, do_sample=False, temperature=cfg.get('answer_temperature', 0.7))
        for d, answer in zip(diagnostics, answers):
            d['generation'] = answer
        answers = [clean_answer(t) for t in answers]
        return (answers, diagnostics)

    def adjudicate(self, questions, images, predictions, details, evaluation=False):
        """Combine independent predictions for each question; no cross-question state."""
        cfg = self.cfg
        answers, diagnostics, indices, chats = ([], [], [], [])
        for i, (q, im) in enumerate(zip(questions, images)):
            candidates = [pred[i] for pred in predictions]
            counts = Counter((a.lower().strip() for a in candidates))
            winner, count = counts.most_common(1)[0]
            answer = next((a for a in candidates if a.lower().strip() == winner))
            answers.append(answer)
            diagnostics.append({'candidates': candidates, 'box': details[0][i].get('box')})
            if cfg.get('combine', 'judge') == 'vote' or len(counts) == 1:
                continue
            if cfg.get('judge_open_only', False) and (not (q['question'].strip().lower().startswith('what') and question_kind(q['question']) in ('function', 'category', 'context'))):
                continue
            views = [resized(im, cfg.get('judge_size', 2048))]
            labels = ['Complete image for the current question:']
            boxes = []
            for source_index, detail in enumerate(details):
                box = detail[i].get('box')
                if box and (box[2] - box[0]) * (box[3] - box[1]) < 800000:
                    if any((sum((abs(a - b) for a, b in zip(box, prev))) < 100 for prev in boxes)):
                        continue
                    boxes.append(box)
                    crop, _ = crop_box(im, box, cfg.get('judge_context_expand', 3.0) if question_kind(q['question']) == 'context' else 1.8, 0.1, False)
                    views.append(resized(crop, cfg.get('judge_crop_size', 1280), cfg.get('crop_min_side', 0)))
                    labels.append('Additional detail around one proposed target location; verify that it is the object the question describes:')
                    if len(boxes) >= cfg.get('judge_max_crops', 2):
                        break
            prompt = self.answer_prompt(q['question'], q['image'] if evaluation else None)
            prompt += '\nIndependent inspections using different image views proposed these answers:\n'
            for n, candidate in enumerate(candidates):
                prompt += f'{n + 1}. {candidate}\n'
            prompt += 'Re-examine the image and resolve the disagreement. Check the identity and location of the target carefully. A proposed answer may be mistaken; use the visible evidence to choose or correct it. Return the precise short answer.'
            if cfg.get('reasoning', False):
                prompt += ' Return JSON with "evidence" and "answer".'
            indices.append(i)
            chats.append(self.chat(views, prompt, labels))
        if chats:
            judged = self.generate(chats, cfg.get('max_new_tokens', 224))
            for i, text in zip(indices, judged):
                answers[i] = clean_answer(text)
                diagnostics[i]['judgment'] = text
        return (answers, diagnostics)
