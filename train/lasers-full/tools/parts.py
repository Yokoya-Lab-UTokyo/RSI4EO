"""Read configs/parts.json for train.sh.

usage: parts.py stages <part|all>   stages to run in this job, one per line, in stages.tsv order
       parts.py needs <stage>       stages whose outputs <stage> reads, one per line
       parts.py external <part>     stages outside <part> that its stages read (must be done first)
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(newline='\n')
cfg = json.load(open(R / 'configs' / 'parts.json'))
order = [l.split('\t')[0] for l in (R / 'configs' / 'stages.tsv').read_text().splitlines() if l.strip() and not l.startswith('#')]


def die(msg):
    sys.stderr.write(f'parts.py: {msg}\n'); sys.exit(2)


if len(sys.argv) != 3:
    die(__doc__)
cmd, arg = sys.argv[1:]
if cmd == 'stages':
    if arg == 'all':
        print('\n'.join(order))
    elif arg in cfg['parts']:
        mine = set(cfg['parts'][arg]['stages'])
        print('\n'.join(s for s in order if s in mine))
    else:
        die(f'unknown part {arg}; known: all, {", ".join(cfg["parts"])}')
elif cmd == 'needs':
    if arg not in cfg['stage_needs']:
        die(f'unknown stage {arg}')
    print('\n'.join(cfg['stage_needs'][arg]))
elif cmd == 'external':
    if arg not in cfg['parts']:
        die(f'unknown part {arg}')
    mine = set(cfg['parts'][arg]['stages'])
    ext = sorted({n for s in mine for n in cfg['stage_needs'][s] if n not in mine})
    print('\n'.join(ext))
else:
    die(__doc__)
