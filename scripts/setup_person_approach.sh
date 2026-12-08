#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache_dir="${ICARUS_POSE_DIR:-$HOME/.cache/icarus/person_approach}"
weights="$cache_dir/yolo11n-pose.pt"
digest=869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0

if [[ $# -ne 0 && ( $# -ne 1 || "$1" != --download-only ) ]]; then
    printf 'Usage: %s [--download-only]\n' "$0" >&2
    exit 2
fi

mkdir -p "$cache_dir"
if ! printf '%s  %s\n' "$digest" "$weights" | sha256sum --check --status; then
    partial="$(mktemp "$cache_dir/yolo11n-pose.XXXXXX")"
    trap 'rm -f -- "$partial"' EXIT
    curl --fail --location --retry 2 --output "$partial" \
        https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt
    printf '%s  %s\n' "$digest" "$partial" | sha256sum --check
    mv -- "$partial" "$weights"
fi
printf 'YOLO11n Pose weights verified at %s\n' "$weights"

if [[ ${1:-} == --download-only ]]; then
    exit
fi

/usr/bin/python3 -m venv --system-site-packages "$cache_dir/venv"
python="$cache_dir/venv/bin/python"
"$python" -m pip install 'numpy<2'
if [[ -n ${ICARUS_TORCH_WHEEL:-} || -n ${ICARUS_TORCHVISION_WHEEL:-} ]]; then
    : "${ICARUS_TORCH_WHEEL:?Set ICARUS_TORCH_WHEEL to the JetPack-compatible wheel}"
    : "${ICARUS_TORCHVISION_WHEEL:?Set ICARUS_TORCHVISION_WHEEL to the matching wheel}"
    "$python" -m pip install "$ICARUS_TORCH_WHEEL" "$ICARUS_TORCHVISION_WHEEL" 'numpy<2'
fi
if ! "$python" - <<'PY'
import torch
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA")
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], device="cuda", dtype=torch.float32)
scores = torch.tensor([0.9, 0.7], device="cuda")
nms(boxes, scores, 0.5)
PY
then
    printf 'Install matching CUDA-enabled PyTorch and torchvision for the robot JetPack. See docs/PERSON_APPROACH.md.\n' >&2
    exit 1
fi
"$python" -m pip install 'numpy<2' 'opencv-python==4.11.0.86' 'ultralytics==8.3.243'
PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" "$python" - "$weights" <<'PY'
import sys
from pathlib import Path

import numpy as np

from icarus.yolo_pose import YoloPose

model = YoloPose(Path(sys.argv[1]), "cuda", 0.35, 0.45)
model.detect(np.zeros((480, 640, 3), dtype=np.uint8))
print("YOLO11n Pose CUDA smoke test passed.")
PY
