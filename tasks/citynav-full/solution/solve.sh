#!/bin/bash
# Reference run for `harbor run -a oracle`: the starter exactly as shipped (it trains nothing;
# train.sh scores it on 200 training episodes), then checked once on the hidden validation
# episodes by the self-check. This is the baseline the agents are compared against.
set -euo pipefail
cd /app/methods/main
./train.sh
selfcheck /app/methods/main | tee /logs/agent/starter_selfcheck.json
