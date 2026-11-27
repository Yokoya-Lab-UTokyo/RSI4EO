#!/bin/sh
# The starter trains nothing (both models are used as they are); this only scores it on 200
# labelled training queries. Wrap any training of yours in `timeout 4h` too.
set -eu
cd "$(dirname "$0")"
rm -rf /tmp/starter-train-check
timeout 4h python3 predict.py --input /app/data/train --output /tmp/starter-train-check --limit 200
timeout 1h python3 evaluate.py /tmp/starter-train-check
