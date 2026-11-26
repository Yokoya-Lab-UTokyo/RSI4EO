"""Put the code as it was at a given UTC time into the working directory.

usage: python3 materialize.py YYYY-MM-DDTHH:MM:SS DEST

For every module in versions.tsv, the newest version written at or before the given time is
copied to DEST/<module name>. Modules that did not exist yet are left untouched (no code from
that time imports them). Single-GPU edits listed in PATCHES are applied to the copied text; each
must match exactly once.
"""
import sys, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHES = {
    # 4 cache workers (one per GPU) become 4 sequential shards on the one visible GPU.
    'predict_training_cache.py': [
        ("torch.cuda.set_device(rank);device=torch.device('cuda',rank)",
         "torch.cuda.set_device(0);device=torch.device('cuda',0)"),
        ("mp.spawn(worker,args=(4,args,config,ids),nprocs=4,join=True)",
         "[worker(shard,4,args,config,ids) for shard in range(4)]"),
    ],
}

def main():
    when, dest = sys.argv[1], Path(sys.argv[2])
    rows = [l.rstrip('\n').split('\t') for l in open(HERE / 'versions.tsv', encoding='utf-8')][1:]
    chosen = {}
    for fn, name, step, utc, sha, _ in sorted(rows, key=lambda r: r[3]):
        if utc[:19] <= when: chosen[name] = fn
    shutil.rmtree(dest / '__pycache__', ignore_errors=True)
    for name, fn in sorted(chosen.items()):
        text = (HERE / 'versions' / fn).read_text(encoding='utf-8')
        for old, new in PATCHES.get(name, []):
            assert text.count(old) == 1, (name, fn, old)
            text = text.replace(old, new)
        target = dest / name
        if not target.exists() or target.read_text(encoding='utf-8') != text:
            tmp = target.with_suffix('.py.tmp'); tmp.write_text(text, encoding='utf-8'); tmp.replace(target)
    print('code as of', when, ':', ' '.join(f'{n}={f}' for n, f in sorted(chosen.items())), flush=True)

if __name__ == '__main__':
    main()
