"""Score a policy on training episodes exactly as the self-check and the grader score them.

    python3 evaluate.py [--limit N] [--episodes ids.json] -- <command that runs run.sh's job>

Simplest use: serve training episodes over a socket and run your run.sh against it:

    python3 evaluate.py --limit 400 -- ./run.sh {input} /tmp/out

{input} is replaced by the directory holding sim.sock. Prints SR, NE, OSR and SPL.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/opt/citynav")
from citynav.local import navigator_from_dir  # noqa: E402
from citynav.server import SimServer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="/app/data/train")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--episodes", help="JSON list of episode ids to use")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    ids = json.loads(Path(a.episodes).read_text()) if a.episodes else None
    nav = navigator_from_dir(a.set, ids, a.limit)
    d = Path(tempfile.mkdtemp(prefix="citynav_eval_"))
    (d / "episodes.json").write_text(json.dumps([nav.public(i) for i in range(len(nav.episodes))]))
    (d / "scenes.json").write_text(json.dumps(nav.scene_info))
    srv = SimServer(nav, str(d / "sim.sock")).start()
    try:
        rc = subprocess.call([c.replace("{input}", str(d)) for c in cmd])
    finally:
        srv.close()
    summary, _ = nav.results()
    print(json.dumps(summary, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
