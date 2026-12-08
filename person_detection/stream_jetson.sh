#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv-jetson/bin/python ]]; then
    printf '%s\n' 'Set up .venv-jetson using the MARS instructions in README.md.' >&2
    exit 1
fi

exec .venv-jetson/bin/python detect_lying_video.py \
    --require-cuda --stream-port 8766 "$@"
