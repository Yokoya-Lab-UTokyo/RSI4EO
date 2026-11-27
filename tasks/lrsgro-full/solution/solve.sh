#!/bin/bash
# Reference run for `harbor run -a oracle`: the starter exactly as shipped, then checked once on
# the hidden validation set by the self-check. This is the baseline the agents are compared
# against, not an upper bound.
set -euo pipefail
cd /app/methods/main
# training-free: nothing to train
selfcheck /app/methods/main | tee /logs/agent/starter_selfcheck.json
