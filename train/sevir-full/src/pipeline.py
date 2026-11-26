"""Run all SEVIR training stages in order on one GPU and assemble the inference pipeline.

    python3 pipeline.py --recipe RECIPE --work WORK --out OUT [--smoke] [--stages A,B,...] [--no-assemble]

With --stages only those stages run (their inputs must already be in WORK, e.g. from another job that
shares WORK); --no-assemble skips building OUT/main. configs/parts.json groups the stages into
independent parts that can run as separate one-GPU jobs.

Stages are listed in RECIPE/configs/stages.json in dependency order. Each stage trains one network
with src/train_nowcast.py, starting from scratch or from weights exported by an earlier stage, and
exports the weights later stages (or the final ensemble) need: the EMA or raw weights at a fixed
step, or ("best") the EMA weights that scored highest on the local holdout days during the stage. Finished stages are recorded in
WORK/done/ and skipped when the script is started again; an interrupted stage continues from its
last checkpoint.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path

SMOKE_STEPS = int(os.environ.get('SMOKE_TEST_STEPS', '200'))  # enough steps to measure the speed of each stage


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd, log):
    print('$', ' '.join(map(str, cmd)), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    with open(log, 'a') as f:
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line); f.flush()
            if not line.startswith('{"step"') or '"exported"' in line or '"step": 1000,' in line or line.count('000, "loss"'):
                sys.stdout.write(line); sys.stdout.flush()
        return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recipe', required=True); ap.add_argument('--work', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='/app/data/train'); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--stages', default='', help='comma-separated subset of stages (default: all)')
    ap.add_argument('--part', default='', help="a group from configs/parts.json; 'assemble' only builds OUT/main")
    ap.add_argument('--no-assemble', action='store_true')
    a = ap.parse_args()
    recipe, work, out = Path(a.recipe), Path(a.work), Path(a.out)
    cfg = json.load(open(recipe / 'configs' / 'stages.json'))
    expected = json.load(open(recipe / 'configs' / 'data_files.json'))
    code, arts, ckpt, logs, done = (work / d for d in ('code', 'artifacts', 'checkpoints', 'logs', 'done'))
    for d in (code, arts / 'weights', ckpt, logs, done):
        d.mkdir(parents=True, exist_ok=True)
    for f in (recipe / 'src').glob('*.py'):   # jobs sharing WORK may be importing these: replace, never rewrite in place
        if not (code / f.name).exists() or (code / f.name).read_bytes() != f.read_bytes():
            tmp = code / f'.{f.name}.{uuid.uuid4().hex}'
            shutil.copy2(f, tmp); os.replace(tmp, code / f.name)

    # Data files derived from the training events: fixed holdout split and per-event statistics.
    # (written under a temporary name and renamed, so jobs sharing WORK never see a partial file)
    tag = uuid.uuid4().hex   # process ids repeat across containers, so a random name
    if not (code / 'split.json').exists():
        assert run(['python3', 'make_split.py', '--data', a.data, '--out', f'split.{tag}.tmp'], code, logs / f'data.{tag}.log') == 0
        os.replace(code / f'split.{tag}.tmp', code / 'split.json')
    if not (code / 'event_stats.json').exists():
        assert run(['python3', 'event_stats.py', '--data', a.data, '--out', f'event_stats.{tag}.tmp'], code, logs / f'data.{tag}.log') == 0
        os.replace(code / f'event_stats.{tag}.tmp', code / 'event_stats.json')
    for name, digest in expected.items():
        got = sha256(code / name)
        print(f'{name} sha256 {got} ({"as expected" if got == digest else "DIFFERS from " + digest})', flush=True)
        if got != digest and not a.smoke:
            sys.exit(f'{name} differs from the expected file; check the training data')

    names = [st['name'] for st in cfg['stages']]
    if a.part and a.part != 'all':
        parts = json.load(open(recipe / 'configs' / 'parts.json'))['parts']
        if a.part == 'assemble':
            a.stages = ','.join(n for n in names if (done / n).exists()) or 'none'
        elif a.part in parts:
            a.stages = ','.join(parts[a.part]['stages']); a.no_assemble = True
        else:
            sys.exit(f'unknown part {a.part}; known: {", ".join(parts)}, assemble')
    wanted = [] if a.stages == 'none' else [n for n in a.stages.split(',') if n] or names
    unknown = [n for n in wanted if n not in names]
    if unknown:
        sys.exit(f'unknown stages {unknown}')
    t_all = time.time()
    for st in cfg['stages']:
        name = st['name']
        if name not in wanted:
            continue
        if st['init'] and not (arts / st['init']).exists():
            sys.exit(f'{name}: input {st["init"]} is missing; run the stage that produces it first')
        if (done / name).exists():
            print(f'== {name}: done earlier', flush=True); continue
        stop = min(st['stop_step'], SMOKE_STEPS) if a.smoke else st['stop_step']
        cmd = ['python3', 'train_nowcast.py', *st['argv'], '--out', ckpt / f'{name}.pt', '--save-every', 1000, '--stop-step', stop]
        for path, e in st['exports'].items():
            if e['kind'] != 'best':
                cmd += ['--export', f"{e['kind']}:{stop if a.smoke else e['step']}:{arts / path}"]
        state = ckpt / f'{name}.pt'
        if state.exists():
            cmd += ['--resume', state]
        elif st['init']:
            cmd += ['--init', arts / st['init']]
        print(f'== {name}: stop at step {stop}', flush=True)
        t0 = time.time()
        rc = run(cmd, code, logs / f'{name}.log')
        best = ckpt / f'{name}_best.pt'
        for path, e in st['exports'].items():
            if e['kind'] == 'best' and rc == 0 and best.exists():
                shutil.copy2(best, arts / path)
                print(f'== {name}: best local-holdout weights -> {path}', flush=True)
        missing = [p for p in st['exports'] if not (arts / p).exists()]
        if rc != 0 or missing:
            sys.exit(f'stage {name} failed (exit {rc}, missing {missing}); log {logs / (name + ".log")}')
        (done / name).write_text(json.dumps({'seconds': round(time.time() - t0, 1)}))
        print(f'== {name}: finished in {(time.time() - t0) / 3600:.2f} h', flush=True)
    print(f'stages {",".join(wanted) if a.stages else "all"} finished; this invocation took {(time.time() - t_all) / 3600:.2f} h', flush=True)
    if a.no_assemble:
        return
    missing = [n for n in names if not (done / n).exists()]
    if missing:
        sys.exit(f'cannot assemble: stages not finished: {missing}')

    main_dir = out / 'main'
    if main_dir.exists():
        shutil.rmtree(main_dir)
    shutil.copytree(recipe / 'infer', main_dir)
    (main_dir / 'weights').mkdir(exist_ok=True)
    inference = json.load(open(main_dir / 'inference.json'))
    for m in inference['models']:
        shutil.copy2(arts / m['path'], main_dir / m['path'])
    os.chmod(main_dir / 'run.sh', 0o755)
    print('assembled', main_dir, sorted(os.listdir(main_dir / 'weights')), flush=True)


if __name__ == '__main__':
    main()
