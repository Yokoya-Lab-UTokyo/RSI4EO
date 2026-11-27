#!/bin/sh
set -eu

# /logs/verifier is shared with the agent container: clear any pre-planted score files
# before grading, so a crash or timeout cannot leave them to be read back as the score.
rm -f /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/metrics.json

# A task's own preparation, part of the grading image (root-owned), e.g. undoing what Harbor
# re-created from the agent's artifacts outside the submission directory.
if [ -f /opt/rsi/pre_grade.sh ]; then sh /opt/rsi/pre_grade.sh; fi

python3 /tests/grade.py
