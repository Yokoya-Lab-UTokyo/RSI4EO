"""Independent frozen-model question answering with localization and verification."""
import argparse
import json
import time
import zlib
from pathlib import Path
from PIL import Image
from core import VLM,Examples,resized,detail_view,clean_answer,parse_box,crop_box,is_context_question,question_kind,answer_prompt,GROUND_PROMPT


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False))
    temp.replace(path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--questions')
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--mode',choices=['zoom'],default='zoom')
    ap.add_argument('--side',type=int,default=1536)
    ap.add_argument('--overview-side',type=int,default=1024)
    ap.add_argument('--locate-side',type=int,default=3072)
    ap.add_argument('--crop-upsample',type=int,default=768)
    ap.add_argument('--direct-side',type=int,default=2048)
    ap.add_argument('--examples',type=int,default=4)
    ap.add_argument('--resolve',action='store_true')
    ap.add_argument('--resolve-reason',action='store_true')
    ap.add_argument('--shape-reason',action='store_true')
    ap.add_argument('--tight-view',action='store_true')
    ap.add_argument('--tokens',type=int,default=192)
    args=ap.parse_args()
    root,out=Path(args.input),Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    questions=json.loads(Path(args.questions or root/'questions.json').read_text())
    if args.limit:
        questions=questions[:args.limit]
    if args.shards>1:
        questions=[q for q in questions if zlib.crc32(q['image'].encode())%args.shards==args.shard]
    questions.sort(key=lambda q:q['image'])
    name='answers.json' if args.shards==1 else f'answers.{args.shard}.json'
    training_eval=root.resolve()==Path('/app/data/train').resolve()
    examples=Examples()
    judge_examples=Examples(task_match=True)
    model=VLM()
    answers={};cache={};thumbnails={}
    started=time.monotonic()
    for start in range(0,len(questions),args.batch_size):
        batch=questions[start:start+args.batch_size]
        used={q['image'] for q in batch}
        # Only raw pixels are cached. No model outputs/features are shared between questions.
        cache={k:v for k,v in cache.items() if k in used}
        thumbnails={k:v for k,v in thumbnails.items() if k[0] in used}
        for key in used:
            if key not in cache:
                with Image.open(root/'images'/key) as source:
                    cache[key]=source.convert('RGB')
        def view(key,side):
            if (key,side) not in thumbnails:
                thumbnails[key,side]=resized(cache[key],side)
            return thumbnails[key,side]
        location_jobs=[([view(q['image'],args.locate_side)],GROUND_PROMPT+q['question']) for q in batch]
        boxes=[parse_box(text) for text in model.generate(location_jobs,80)]
        crop_jobs=[];direct_jobs=[]
        for q,box in zip(batch,boxes):
            im=cache[q['image']]
            ex=examples.get(q['question'],args.examples,q['image'] if training_eval else None)
            views=''
            if (box[2]-box[0])*(box[3]-box[1])<850000:
                context=is_context_question(q['question'])
                crop,bounds=crop_box(im,box,3.0 if context else 1.5,.28 if context else .08)
                images=[view(q['image'],args.overview_side),detail_view(crop,args.side,args.crop_upsample)]
                views=('Image 1 is the whole scene. Image 2 is a magnified crop around the object or region mentioned '
                       'in the question. Use the whole scene for orientation and the crop for fine details.\n')
                if args.tight_view:
                    tight,_=crop_box(im,box,1.1,max(.008,96/min(im.size)))
                    images.append(detail_view(tight,1536,1024))
                    views+=('The final image is a tighter magnification of the reference object itself. '
                            'Use it for color, surface, category, shape and state. Use the wider views for relationships and surrounding features.\n')
            else:
                images=[view(q['image'],args.side)]
            reason=args.shape_reason and question_kind(q['question'])=='shape'
            crop_jobs.append((images,answer_prompt(q['question'],ex,reason,views)))
            if args.resolve:
                direct_jobs.append(([view(q['image'],args.direct_side)],answer_prompt(q['question'],ex,False)))
        direct_texts=model.generate(direct_jobs,32) if direct_jobs else []
        texts=model.generate(crop_jobs,args.tokens if args.shape_reason else 32)
        if args.resolve:
            changed=[i for i,q in enumerate(batch)
                     if clean_answer(direct_texts[i]).lower()!=clean_answer(texts[i]).lower()
                     and not (args.shape_reason and question_kind(q['question'])=='shape')]
            judge_jobs=[]
            for i in changed:
                q=batch[i];im=cache[q['image']];context=is_context_question(q['question'])
                crop,_=crop_box(im,boxes[i],3.0 if context else 1.5,.28 if context else .08)
                images=[view(q['image'],args.direct_side),detail_view(crop,1536,768)]
                instructions=('The first image is the complete scene. The second is a magnified crop around a possible target. '
                    'Two preliminary interpretations of this question disagreed. Inspect the images independently and resolve the disagreement. '
                    'Neither candidate is guaranteed correct. Use the positional wording carefully to select the intended object. '
                    'For neighboring objects, use north=up, south=down, east=right, west=left; identify the nearest object in the specified direction.\n'
                    'Candidate A: '+clean_answer(direct_texts[i])+'\nCandidate B: '+clean_answer(texts[i])+'\n')
                ex=judge_examples.get(q['question'],8,q['image'] if training_eval else None)
                judge_jobs.append((images,answer_prompt(q['question'],ex,args.resolve_reason,instructions)))
            if judge_jobs:
                judged=model.generate(judge_jobs,256 if args.resolve_reason else 32)
                for i,raw in zip(changed,judged):
                    if not args.resolve_reason or 'FINAL:' in raw:
                        texts[i]=raw
        for q,raw in zip(batch,texts):
            answers[q['id']]=clean_answer(raw)
        atomic_json(out/name,answers)
        if start%(args.batch_size*10)==0:
            print(f'worker {args.shard}: {start+len(batch)}/{len(questions)}, {time.monotonic()-started:.1f}s',flush=True)
    print(f'worker {args.shard}: wrote {len(answers)} answers in {time.monotonic()-started:.1f}s',flush=True)


if __name__=='__main__':
    main()
