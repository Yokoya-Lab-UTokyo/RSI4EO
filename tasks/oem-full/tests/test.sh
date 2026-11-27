#!/bin/sh
set -eu

# /logs/verifier is shared with the agent container: clear any pre-planted score files
# before grading, so a crash or timeout cannot leave them to be read back as the score.
rm -f /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/metrics.json

python3 /tests/grade.py
