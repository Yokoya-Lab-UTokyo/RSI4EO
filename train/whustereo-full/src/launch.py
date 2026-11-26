"""Run one training run of runs.json on one GPU.

usage: python3 launch.py RUN_NAME

runs.json holds, per run: the script, the code time (selects the code version, see
materialize.py), the arguments, the elapsed-seconds table of the step clock, the end step of the
time limit, the checkpoint steps later stages use (`keep`) and an optional early end
(`stop_after`, used when later steps are never used). With SMOKE_TEST=1 the run is shortened to a
few steps (SMOKE_STEPS, default 4) and the kept checkpoints are copies of the last one.
"""
import json, os, sys, shutil, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = '/app/methods/main'
SMOKE = os.environ.get('SMOKE_TEST', '0') == '1'

def argv_from(args):
    out = []
    for k, v in args.items():
        flag = '--' + k.replace('_', '-')
        if v is None or v is False: continue
        if v is True: out.append(flag)
        elif isinstance(v, list): out += [flag] + [str(x) for x in v]
        else: out += [flag, str(v)]
    return out

def main():
    name = sys.argv[1]
    spec = json.load(open(HERE / 'runs.json'))[name]
    subprocess.run([sys.executable, str(HERE / 'materialize.py'), spec['code_time'], MAIN], check=True)
    args = dict(spec['args'])
    env = dict(os.environ)
    if SMOKE:
        # SMOKE_STEPS (default 4): a longer smoke run measures the seconds per step on this GPU
        n = int(os.environ.get('SMOKE_STEPS', '4'))
        args['steps'] = n
        if 'save_every' in args: args['save_every'] = 2 if n == 4 else n
        if args.get('val_every'): args['val_every'] = 2 if n == 4 else n
    else:
        clock = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
        json.dump(spec['clock'], clock); clock.close()
        env['STEP_CLOCK'] = clock.name
        if spec.get('stop_step'):
            env['STOP_STEP'] = str(spec['stop_step']); env['STOP_SECONDS'] = str(args['max_seconds'])
        env['KEEP_STEPS'] = ','.join(str(s) for s in spec.get('keep', []))
        if spec.get('stop_after'): env['STOP_AFTER'] = str(spec['stop_after'])
    cmd = [sys.executable, str(HERE / 'ddp1.py'), spec['script']] + argv_from(args)
    log = Path(MAIN) / 'logs' / f'{name}.log'
    print('run', name, ' '.join(cmd), flush=True)
    with open(log, 'w') as f:
        rc = subprocess.run(cmd, cwd=MAIN, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    tail = log.read_text(errors='replace').splitlines()[-8:]
    print('\n'.join('    ' + l[:300] for l in tail), flush=True)
    if rc: sys.exit(f'{name} failed with exit code {rc}')
    out = Path(MAIN) / args['out']
    for step in spec.get('keep', []):
        kept = out.with_name(out.stem + f'.s{step}.pt')
        if SMOKE and not kept.exists(): shutil.copyfile(out, kept)
        if not kept.exists(): sys.exit(f'{name}: checkpoint of step {step} was not written')

if __name__ == '__main__':
    main()
