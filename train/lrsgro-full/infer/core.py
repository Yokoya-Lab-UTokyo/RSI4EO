"""Frozen Qwen3-VL inference and prompt examples. No training or learned state."""
import json
import math
import re
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL="/opt/checkpoints/hf/Qwen3-VL-8B-Instruct"
TRAIN=Path("/app/data/train")
Image.MAX_IMAGE_PIXELS=None


def resized(image, side, pixels=None):
    scale = min(1.0, side / max(image.size))
    if pixels:
        scale = min(scale, math.sqrt(pixels / (image.width * image.height)))
    if scale < 1:
        return image.resize((max(32, round(image.width * scale)),
                             max(32, round(image.height * scale))), Image.Resampling.LANCZOS)
    return image.copy()

def detail_view(image, side, upsample=0):
    if upsample and max(image.size) < upsample:
        scale = min(4., upsample / max(image.size))
        image = image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.LANCZOS)
    return resized(image,side)

def clean_answer(text):
    text = text.strip()
    # Decode the model's own final answer; no semantic relabeling.
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        if isinstance(obj, dict) and "answer" in obj:
            text = str(obj["answer"])
    except (ValueError, TypeError):
        matches = re.findall(r'(?:FINAL ANSWER|FINAL|Answer)\s*:\s*(.+)', text, re.I)
        if matches:
            text = matches[-1]
    return text.strip().strip('`"').strip().rstrip('.').strip()

def parse_box(text):
    match = re.search(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', text)
    if not match:
        return [0, 0, 1000, 1000]
    vals = [min(1000., max(0., float(x))) for x in match.groups()]
    x1, x2 = sorted((vals[0], vals[2]))
    y1, y2 = sorted((vals[1], vals[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return [0, 0, 1000, 1000]
    return [x1, y1, x2, y2]

def crop_box(image, box, factor=1.5, minimum=0.08):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2000, (y1 + y2) / 2000
    w, h = max(minimum, (x2-x1) / 1000 * factor), max(minimum, (y2-y1) / 1000 * factor)
    bounds = (max(0, int((cx-w/2)*image.width)), max(0, int((cy-h/2)*image.height)),
              min(image.width, math.ceil((cx+w/2)*image.width)), min(image.height, math.ceil((cy+h/2)*image.height)))
    return image.crop(bounds), bounds

def is_context_question(question):
    return bool(re.search(r'located|surround|adjacent|next to|nearby|neighbor|in front of|behind|beside', question, re.I))

def question_kind(question):
    q = question.lower()
    if re.search(r'how many|number of',q):
        return 'count'
    if re.search(r'colo[u]?r|hue',q):
        return 'color'
    if re.search(r'located|directly|surround|adjacent|next to|in front of|behind|beside|to the (?:left|right|north|south|east|west)',q):
        return 'context'
    if re.search(r'season|time of year',q):
        return 'season'
    if re.search(r'urban or rural|rural or urban',q):
        return 'urban'
    if re.search(r'function|purpose|used for|use of|primar.*use',q):
        return 'function'
    if re.search(r'material|made of|metal|concrete|asphalt|wooden|gravel|turf|paved',q):
        return 'material'
    if re.search(r'shape|circular|rectangular|straight or curved|flat or|sloped|wide|narrow|design',q):
        return 'shape'
    if re.search(r'main type|predominant type|mainly depict|dominat',q) and 'image' in q:
        return 'scene'
    if re.search(r'what type|what kind|container ship or|tanker|bulk carrier',q):
        return 'category'
    if re.search(r'currently|moving|stationary|docked|busy|empty|active|in use|maintained|densely|built',q):
        return 'state'
    if re.search(r'^(is|are|do|does|can|has|have) ',q):
        return 'binary'
    return 'other'

def answer_prompt(question, examples='', reason=False, views=''):
    instructions = (
        'You are interpreting an optical satellite/aerial image. '
        'Answer the question with a single word or a short phrase. '
        'If the question gives alternatives, select the correct alternative using its wording. '
        'For yes/no questions answer yes or no. For counts answer with digits. '
        'Do not include an explanation in the final answer. ')
    if reason:
        output = ('Inspect the relevant visual evidence carefully. Write a brief reasoning paragraph, '
                  'then write FINAL: followed by only the short answer.\n')
    else:
        output = 'Output only the answer.\n'
    return instructions + '\n' + examples + views + output + 'Question: ' + question

GROUND_PROMPT = '''Find the particular object or region referred to in the question in this satellite/aerial image.
Use its positional description (top/bottom/left/right/largest), appearance and surrounding context to identify the correct target.
Return its bounding box as [x_min, y_min, x_max, y_max], using normalized 0-1000 coordinates: the top-left of the image is (0,0), and bottom-right is (1000,1000).
For a question about the whole scene, the overall season, urban/rural, or a count across the whole image, use [0,0,1000,1000].
For a question about what is next to an object, locate that reference object.
Output only a JSON object: {"box": [x_min, y_min, x_max, y_max]}.
Question: '''

class Examples:
    """Retrieve prompt examples from training text; no fitting or answer lookup."""
    def __init__(self, task_match=False):
        questions=json.loads((TRAIN/'questions.json').read_text())
        references=json.loads((TRAIN/'answers.json').read_text())
        self.rows=[(q,references[q['id']]['answer'],self.tokens(q['question'])) for q in questions]
        self.task_match=task_match

    @staticmethod
    def tokens(text):
        stop={'the','a','an','of','is','are','in','this','that','it','image','shown','visible',
              'appear','appears','does','do','to','be','on','at','and','or','with','its','based'}
        return set(re.findall(r'[a-z0-9]+',text.lower()))-stop

    def get(self,question,n,exclude_image=None):
        tokens=self.tokens(question)
        kind=question_kind(question)
        ranked=[]
        for q,answer,qt in self.rows:
            if exclude_image is not None and q['image']==exclude_image:
                continue
            score=len(tokens & qt)/max(1,len(tokens | qt))
            if self.task_match:
                score+=2.0*(kind==question_kind(q['question']))
            ranked.append((score,q['question'],answer))
        ranked.sort(key=lambda item:-item[0])
        chosen=[];seen=set()
        for score,q,answer in ranked:
            key=answer.lower().strip()
            if key in seen:
                continue
            seen.add(key)
            chosen.append(f'Question: {q}\nAnswer: {answer}')
            if len(chosen)>=n:
                break
        return ('These are example questions and short answers from OTHER satellite images. '
                'They illustrate the answer format and vocabulary, not the contents of the current image.\n'
                +'\n\n'.join(chosen)+'\n\nNow inspect the supplied image(s) and answer the current question.\n')


class VLM:
    def __init__(self):
        torch.set_num_threads(4)
        torch.manual_seed(3407)
        self.processor=AutoProcessor.from_pretrained(MODEL)
        self.processor.tokenizer.padding_side='left'
        self.model=AutoModelForImageTextToText.from_pretrained(
            MODEL,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def generate(self,jobs,tokens=32):
        chats=[]
        for images,prompt in jobs:
            content=[{'type':'image','image':im} for im in images]
            content.append({'type':'text','text':prompt})
            chats.append([{'role':'user','content':content}])
        inputs=self.processor.apply_chat_template(chats,tokenize=True,add_generation_prompt=True,
                    return_dict=True,return_tensors='pt',processor_kwargs={'padding':True}).to(self.model.device)
        generated=self.model.generate(**inputs,max_new_tokens=tokens,do_sample=False)
        return self.processor.batch_decode(generated[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
