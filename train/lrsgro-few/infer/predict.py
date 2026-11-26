"""Independent frozen-Qwen predictions, batched across one worker's questions."""
import argparse
import json
import os
import time
import zlib
from collections import OrderedDict
from pathlib import Path
import torch
from inference import Engine, open_rgb, question_kind, is_global

def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    ap.add_argument('--batch-size', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--evaluation', action='store_true', help='Exclude each input image from the training prompt examples')
    ap.add_argument('--diagnostics', action='store_true', help='Save model localization text for local experiments')
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    cfg = json.loads(Path(args.config).read_text())
    if args.batch_size:
        cfg['batch_size'] = args.batch_size
    root = Path(args.input)
    questions = json.loads((root / 'questions.json').read_text())
    if args.limit:
        questions = questions[:args.limit]
    # The filename hash only assigns work to a GPU; it is never used for label matching.
    if args.shards > 1:
        questions = [q for q in questions if zlib.crc32(q['image'].encode()) % args.shards == args.shard]
    questions.sort(key=lambda q: q['image'])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    out_name = 'answers.json' if args.shards == 1 else f'answers.{args.shard}.json'
    answers, diagnostics = ({}, {})
    atomic_json(out / out_name, answers)
    started = time.monotonic()
    if not questions:
        return
    engine = Engine(cfg)
    cache = OrderedDict()

    def process_phase(phase, items, batch_size):
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            images = []
            for q in batch:
                name = q['image']
                if name not in cache:
                    cache[name] = open_rgb(root / 'images' / name)
                cache.move_to_end(name)
                images.append(cache[name])
                while len(cache) > 2:
                    cache.popitem(last=False)
            preds, ds = engine.predict_batch(batch, images, evaluation=args.evaluation)
            for q, pred, diag in zip(batch, preds, ds):
                answers[q['id']] = pred
                if args.diagnostics:
                    diagnostics[q['id']] = diag
            atomic_json(out / out_name, answers)
            if args.diagnostics:
                atomic_json(out / f'diagnostics.{args.shard}.json', diagnostics)
            print(f'worker {args.shard} {phase}: {start + len(batch)}/{len(items)}, {time.monotonic() - started:.1f}s', flush=True)
    if cfg.get('initial_baseline', False):
        engine.cfg = {'mode': 'direct', 'overview_size': 1024, 'plain_prompt': True, 'examples': 0, 'max_new_tokens': 16}
        original_n = engine.examples.n
        engine.examples.n = 0
        process_phase('baseline', questions, 8)
        engine.cfg = cfg
        engine.examples.n = original_n
    if cfg.get('route_batches', False) and cfg.get('routes'):

        def route_key(q):
            kind = question_kind(q['question'])
            if 'local_count' in cfg['routes'] and kind == 'count' and (not is_global(q['question'])):
                key = 'local_count'
            elif 'open' in cfg['routes'] and q['question'].strip().lower().startswith('what') and (kind in ('context', 'category', 'function')):
                key = 'open'
            else:
                key = kind if kind in cfg['routes'] else 'default'
            order = {'scene': 0, 'season': 1, 'urban': 2, 'default': 3, 'local_count': 3, 'open': 4, 'color': 5, 'count': 6}
            return (order.get(key, 3), q['image'])
        questions.sort(key=route_key)
    process_phase('answer', questions, cfg.get('batch_size', 8))
    print(f'wrote {len(answers)} answers to {out / out_name}', flush=True)
if __name__ == '__main__':
    main()
