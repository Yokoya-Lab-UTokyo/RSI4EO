"""Launch independent GPU workers and keep the public answer file current.

Questions are split into a fixed number of shards (4, by image-name hash), so every shard sees the
same batches whatever the number of GPUs. Shards are spread over the GPUs in CUDA_VISIBLE_DEVICES
(or all GPUs listed by nvidia-smi when it is unset); a GPU with several shards runs them one after
another."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

SHARDS=4


def merge(out):
    answers = {}
    for path in sorted(out.glob('answers.*.json')):
        try:
            answers.update(json.loads(path.read_text()))
        except (ValueError, OSError):
            pass
    temp = out/'answers.json.tmp'
    temp.write_text(json.dumps(answers,ensure_ascii=False))
    temp.replace(out/'answers.json')
    return len(answers)


def main():
    root, out = sys.argv[1:3]
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    config = json.loads(Path('config.json').read_text()) if Path('config.json').exists() else {}
    visible = [d.strip() for d in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if d.strip()]
    if visible:
        devices = visible
    else:
        try:
            devices = subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],text=True).split()
        except (OSError,subprocess.SubprocessError):
            devices = ['0']
    args = []
    for key,value in config.items():
        if value is True:
            args.append('--'+key.replace('_','-'))
        elif value is not False and value is not None:
            args.extend(['--'+key.replace('_','-'),str(value)])
    workers=[]
    def stop(signum,frame):
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        merge(out)
        sys.exit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    pending={device:[i for i in range(SHARDS) if i%len(devices)==k] for k,device in enumerate(devices)}
    def start(device):
        i=pending[device].pop(0)
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=device,TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
        return subprocess.Popen([sys.executable,'predict.py','--input',root,'--output',str(out),
                       '--shards',str(SHARDS),'--shard',str(i)]+args,env=env)
    running={device:start(device) for device in devices if pending[device]}
    workers.extend(running.values())
    codes=[]
    while running:
        for device,worker in list(running.items()):
            if worker.poll() is not None:
                codes.append(worker.returncode)
                if pending[device]:
                    running[device]=start(device);workers.append(running[device])
                else:
                    del running[device]
        merge(out)
        time.sleep(3)
    count=merge(out)
    print(f'Merged {count} answers. Worker exit codes: {codes}',flush=True)
    if any(codes):
        sys.exit(1)


if __name__=='__main__':
    main()
