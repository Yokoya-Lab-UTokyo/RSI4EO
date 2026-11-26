#!/bin/bash
set -euo pipefail
method_root="$(cd -- "$(dirname -- "$0")" && pwd)"
prediction_input="$(realpath -- "$1")"
prediction_output="$(realpath -m -- "$2")"
exec "$method_root/runtime_218/run.sh" "$prediction_input" "$prediction_output"
