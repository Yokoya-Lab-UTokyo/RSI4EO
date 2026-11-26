#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python3 launch.py "$1" "$2"
