"""Run one training stage, or assemble the inference pipeline.

    python3 stage.py <stage name>      run that stage (skipped when $WORK/done/<name> exists)
    python3 stage.py --assemble        build $OUT/main from infer/ and the trained weights
    python3 stage.py --list <group>    stage names of a group in run order (all: every stage)
    python3 stage.py --ready <group>   fail unless every stage of the groups it depends on is done

Environment: RECIPE (this recipe), WORK (caches, checkpoints, logs; kept across jobs), OUT,
TRAIN_SEED, SMOKE_TEST (1: a few training steps and a small input subset, same code paths),
TRAIN_SEEDS_FILE (per-stage seeds, default configs/seeds.json: {"stages": {"<stage>": <seed>}};
a stage listed there gets that seed as TRAIN_SEED, every other stage keeps TRAIN_SEED),
STRICT_DETERMINISTIC (see boot.py).
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

RECIPE = Path(os.environ.get('RECIPE') or Path(__file__).resolve().parents[1])
WORK = Path(os.environ['WORK'])
SMOKE = os.environ.get('SMOKE_TEST', '0') == '1'
SMOKE_STEPS = os.environ.get('SMOKE_STEPS', '20')
sys.path.insert(0, str(RECIPE / 'tools'))
from stages import BY_NAME, FINAL_WEIGHTS, GROUPS, STAGES  # noqa: E402

EPOCHS = json.loads((RECIPE / 'code' / 'epochs.json').read_text())


def say(*a):
    print('[stage]', time.strftime('%H:%M:%S'), *a, flush=True)


def code_tree(epoch, name):
    """The scripts of code version <epoch> (code/epochs.json), plus the ensemble configs.
    One folder per stage, so stages running at the same time in different jobs share no working folder."""
    tree = WORK / 'code' / f'{name}.e{epoch:04d}'
    if (tree / '.complete').exists():
        return tree
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    for name, version in EPOCHS[str(epoch)].items():
        shutil.copyfile(RECIPE / 'code' / 'versions' / name / version, tree / name)
    for p in sorted((RECIPE / 'configs').glob('teacher*.json')):
        shutil.copyfile(p, tree / p.name)
    for sub in ('weights', 'logs'):
        (WORK / sub).mkdir(exist_ok=True)
        (tree / sub).symlink_to(WORK / sub, target_is_directory=True)
    (tree / '.complete').write_text('')
    return tree


def expected_inputs():
    if SMOKE:
        return len((WORK / 'smoke_ids.txt').read_text().split())
    return len(list(Path('/app/data/train/inputs').glob('S2_*.npy')))


def stage_seed(name):
    """Seed of one stage: the per-stage table if it lists the stage, else TRAIN_SEED."""
    table = Path(os.environ.get('TRAIN_SEEDS_FILE') or RECIPE / 'configs' / 'seeds.json')
    stages = json.loads(table.read_text()).get('stages', {}) if table.exists() else {}
    return str(stages.get(name, os.environ.get('TRAIN_SEED', '20261125')))


def run(name):
    st = BY_NAME[name]
    done = WORK / 'done' / name
    if done.exists():
        say(name, 'already done')
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    if st['link']:
        link, target = (Path('/app/pseudo') / x for x in st['link'])
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target, target_is_directory=True)
        done.write_text('link\n')
        say(name, '->', target)
        return
    tree = code_tree(st['epoch'], name)
    argv = shlex.split(st['cmd'])
    script = str(RECIPE / argv[0]) if argv[0].startswith('steps/') else argv[0]
    args = argv[1:]
    seed = stage_seed(name)
    env = dict(os.environ, **st['env'], PYTHONHASHSEED='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', TRAIN_SEED=seed,
               KEEP_STEPS=','.join(map(str, st['keep'])), STOP_AFTER_STEP=str(st['stop']),
               PSEUDO_COUNT=str(expected_inputs()))
    if SMOKE:
        env.update(SMOKE_IDS=str(WORK / 'smoke_ids.txt'), STOP_AFTER_STEP='0')
        if '--steps' in args:
            args[args.index('--steps') + 1] = SMOKE_STEPS
        if argv[0] == 'features.py':
            args += ['--inputs', str(WORK / 'smoke_inputs')]
    log = WORK / 'logs' / f'repro_{name}.log'
    say(name, f'(code of step {st["epoch"]}, seed {seed}):', shlex.join([argv[0]] + args))
    t0 = time.time()
    with open(log, 'w') as f:
        rc = subprocess.run([sys.executable, str(RECIPE / 'tools' / 'boot.py'), script] + args,
                            cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        sys.stdout.write(log.read_text()[-4000:])
        raise SystemExit(f'stage {name} failed with exit code {rc}; full log {log}')
    weights = WORK / 'weights'
    out = args[args.index('--out') + 1] if '--out' in args else None
    for step in st['keep']:
        stem = Path(out).stem if out else None
        kept = weights / f'{stem}_s{step}.pt'
        if not kept.exists():
            if not SMOKE:
                raise SystemExit(f'stage {name}: checkpoint {kept.name} was not written')
            shutil.copyfile(weights / f'{stem}.pt', kept)     # smoke runs stop long before <step>
    for src, dst in st['after']:
        shutil.copyfile(weights / src, weights / dst)
    for folder in st['count']:
        n = len(list((Path('/app/pseudo') / folder).glob('*.npy')))
        if n != expected_inputs():
            raise SystemExit(f'stage {name}: /app/pseudo/{folder} has {n} files, expected {expected_inputs()}')
    done.write_text(f'{time.time() - t0:.0f} s\n')
    say(name, f'finished in {time.time() - t0:.0f} s')


def assemble():
    main = Path(os.environ['OUT']) / 'main'
    if main.exists():
        shutil.rmtree(main)
    shutil.copytree(RECIPE / 'infer', main, ignore=shutil.ignore_patterns('OVERLAY_DELETE'))
    (main / 'runtime_218' / 'weights').mkdir(exist_ok=True)
    for dst, src in FINAL_WEIGHTS.items():
        shutil.copyfile(WORK / 'weights' / src, main / 'runtime_218' / 'weights' / dst)
    for p in main.rglob('*.sh'):
        p.chmod(0o755)
    say('assembled', main)


def group_list(group):
    if group == 'all':
        return [s['name'] for s in STAGES]
    return next(m for g, _, m in GROUPS if g == group)


def ready(group):
    if group == 'all':
        return
    after = next(a for g, a, _ in GROUPS if g == group)
    missing = [n for g, _, m in GROUPS if g in after for n in m if not (WORK / 'done' / n).exists()]
    if missing:
        raise SystemExit(f'group {group}: stages of earlier groups not finished: {" ".join(missing)}')


if __name__ == '__main__':
    if sys.argv[1] == '--assemble':
        assemble()
    elif sys.argv[1] == '--list':
        print(' '.join(group_list(sys.argv[2])))
    elif sys.argv[1] == '--ready':
        ready(sys.argv[2])
    else:
        run(sys.argv[1])
