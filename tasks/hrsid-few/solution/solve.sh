#!/bin/bash
# Reference run for `harbor run -a oracle` (hidden-validation variant): the starter trained
# exactly as shipped, then checked once on the hidden validation images by the self-check.
# This is the baseline the agents are compared against, not an upper bound.
set -euo pipefail
cd /app/methods/main
./train.sh
selfcheck /app/methods/main | tee /logs/agent/starter_selfcheck.json
