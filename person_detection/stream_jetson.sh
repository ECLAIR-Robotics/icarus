#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=.venv-jetson/bin/python
if [[ ! -x "$python" ]]; then
    python=.venv/bin/python
fi
if [[ ! -x "$python" ]]; then
    printf '%s\n' 'Set up .venv-jetson using the MARS instructions in README.md.' >&2
    exit 1
fi

exec "$python" detect_lying_video.py \
    --require-cuda --stream-port 8766 "$@"
