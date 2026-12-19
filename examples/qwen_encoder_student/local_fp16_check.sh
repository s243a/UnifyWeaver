#!/usr/bin/env bash
# John's local fp16 check: pin (first run only), then run on the GPU.
#   bash local_fp16_check.sh
set -euo pipefail
cd "$(dirname "$0")"
if grep -q PIN_ME configs/local_fp16_check.pins.yaml; then
  python pin_models.py --config configs/local_fp16_check.yaml --write
fi
python pin_models.py --config configs/local_fp16_check.yaml --verify
python local_fp16_check.py --config configs/local_fp16_check.yaml --device gpu "$@"
