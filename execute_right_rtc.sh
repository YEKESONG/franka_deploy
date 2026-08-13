#!/usr/bin/env bash
# 单臂 RTC 部署。服务端需先起 franka_acot/scripts/serve_policy.py（已自预热）。
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# RTC 时序（--hz 35）：exec-every 5 → 路点间隔 143ms；
# rtc-exec-frames 15 → 切换周期 429ms，即单次推理必须 < 429ms；
# actions-per-query 30 → 跑道 857ms，切换点后仍留 15 帧余量不会碰到 v=0 末点。
python remote_acot_1_right_rtc.py \
  --prompt "clean the desktop" \
  --execute \
  --actions-per-query 25 \
  --exec-every 15 \
  --rtc-exec-frames 15 \
  --rtc-blend-frames 10 \
  --vel-margin 0.3 \
  --grasp-force 0.3 \
  --gripper-speed 0.15 \
  --grasp-thresh 0.9 \
  --compliant \
  --skip-init \
  --model 0 \
  --dynamics 0.15
