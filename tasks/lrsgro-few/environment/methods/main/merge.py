"""Join the answers.<k>.json files the per-GPU processes write into one answers.json."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
answers = {}
for part in sorted(out.glob("answers.*.json")):
    try:
        answers.update(json.loads(part.read_text()))
    except ValueError:              # a part that is being rewritten at this moment: next round
        pass
tmp = out / "answers.json.tmp"
tmp.write_text(json.dumps(answers, ensure_ascii=False))
tmp.replace(out / "answers.json")
print(f"merged {len(answers)} answers", flush=True)
