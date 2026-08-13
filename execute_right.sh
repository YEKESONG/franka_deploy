#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

python remote_acot_1_right.py \
  --prompt "clean the desktop" \
  --execute \
  --actions-per-query 25 \
  --exec-every 15 \
  --vel-margin 0.3 \
  --grasp-force 0.3 \
  --gripper-speed 0.15 \
  --grasp-thresh 0.8 \
  --blocking \
  --compliant \
  --skip-init \
  --model 0 \
  --dynamics 0.15