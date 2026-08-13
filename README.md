# franka_deploy

**English** | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20PREEMPT__RT-lightgrey.svg)](https://frankaemika.github.io/docs/installation_linux.html)

Robot-side deployment scripts for running a **Vision-Language-Action (VLA) policy** on **Franka Research 3 (FR3)** arms.

The policy itself runs on a remote inference server (an [openpi](https://github.com/Physical-Intelligence/openpi)-style
WebSocket policy server). This repository is the **client**: it reads the real robot state and RealSense camera
frames, sends them to the server, and streams the returned action chunks back to the arms through
[franky](https://github.com/TimSchneider42/franky) / libfranka — with velocity capping, joint-limit clamping,
collision reflexes and a compliant mode on top.

> ⚠️ **This code moves a real robot arm.** Every script is a dry run by default and only actuates hardware when
> you pass `--execute`. Keep the external enabling device / e-stop within reach at all times.

---

## Features

- **Two hardware configurations** — dual-arm (16-D state/action, 3 cameras) and single-arm (8-D, 2 cameras).
- **Real-Time Chunking (RTC)** — overlapping inference and motion so the arm never stops at chunk boundaries
  (`remote_acot_1_right_rtc.py`).
- **Smooth chunk execution** — action chunks are downsampled into a single `JointWaypointMotion` with per-waypoint
  velocities, so there is no braking between waypoints.
- **Safety layers** — joint-limit clamping, per-joint velocity capping with a configurable margin, fatal-reflex
  detection (collision / torque / e-stop) that triggers a clean stop, and an optional compliant mode
  (lower joint impedance + raised collision thresholds).
- **Bring-up and debugging utilities** — homing, gripper recovery, RealSense USB reset, dataset replay,
  and observation dumping for offline inspection.

---

## Repository layout

| File | Purpose |
| --- | --- |
| `remote_acot_1.py` | Dual-arm online deployment. Also the shared library: cameras, waypoint building, velocity caps, safety checks. |
| `remote_acot_1_right.py` | Single-arm deployment (right arm only), reusing the helpers from `remote_acot_1.py`. |
| `remote_acot_1_right_rtc.py` | Single-arm deployment with **Real-Time Chunking**. No non-RTC path. |
| `execute.sh` / `execute_right.sh` / `execute_right_rtc.sh` | Ready-to-edit launch wrappers with tuned flags for the three clients above. |
| `init.py` | Move both arms to the recorded init pose and run a gripper self-test. |
| `init_right.py` | Same, right arm only. Arm and gripper are homed in parallel. |
| `home_gripper.py` | Minimal gripper-only homing tool (recovers a gripper stuck against its hard limit). |
| `reset_realsense.py` | Kill processes still holding the RealSense video nodes, then hardware-reset the cameras and wait for them to re-enumerate. |
| `replay_dataset.py` | Replay a LeRobot episode's action sequence on the real dual-arm setup (no model, no cameras). |
| `replay_wuji_vr_dataset.py` | Replay a Wuji VR LeRobot dataset: right FR3 (link8 pose) + 20-DoF Wuji hand, orchestrated across two Docker containers. |

> Source comments and CLI help strings are written in Chinese.

---

## Requirements

### Hardware

- 1–2 × Franka Research 3 arms with Franka Hand grippers, reachable over the robot network.
- 2–3 × Intel RealSense cameras (a top/overview camera plus one wrist camera per arm).
- A control PC on a real-time (`PREEMPT_RT`) Linux kernel — see the
  [Franka installation guide](https://frankaemika.github.io/docs/installation_linux.html).

### Software

| Dependency | Notes |
| --- | --- |
| Python | 3.10 or 3.11 |
| [`franky`](https://github.com/TimSchneider42/franky) | Python bindings for libfranka (`pip install franky-control`) |
| [`openpi-client`](https://github.com/Physical-Intelligence/openpi) | `WebsocketClientPolicy` used to talk to the policy server |
| `pyrealsense2` | RealSense color streams |
| `numpy`, `opencv-python` | Array handling and image resizing |

```bash
python -m pip install numpy opencv-python pyrealsense2 franky-control
# openpi-client: install from the openpi repository (packages/openpi-client)
```

A running policy server is required as well. `--model 0` connects to `--server-host0` over the default
WebSocket port (80, i.e. behind a reverse proxy); `--model 1` connects to `--server-host1:--server-port`
(use this when the server runs on the same machine, e.g. `--model 1 --server-host1 localhost --server-port 8000`).

---

## Configure for your setup

All site-specific values are plain CLI defaults — override them on the command line or edit the defaults once:

| Flag | Default in this repo | What to set it to |
| --- | --- | --- |
| `--left-host` / `--right-host` | `172.16.0.3` / `172.16.0.2` | Your arms' IP addresses (FCI must be enabled) |
| `--top-cam` / `--left-cam` / `--right-cam` | RealSense serial numbers | The serial numbers printed by `rs-enumerate-devices` |
| `--server-host0` | `policy-server.example.com` | **Placeholder — set your own policy server hostname** |
| `--server-host1` / `--server-port` | `172.16.0.1` / `8000` | Your policy server when addressed directly by IP/port |
| `--init-parquet` | a `~/lerobot_data/...` path | A LeRobot episode whose first frames define the start pose |
| `--prompt` | `clean the desktop` | The language instruction for your task |

Init joint configurations (`LEFT_INIT_Q` / `RIGHT_INIT_Q` in `init.py` and `init_right.py`, mirrored in
`HOME_Q_BY_HOST` in `remote_acot_1.py`) were recorded on one specific cell. **Re-record them for your own
workspace before running anything with `--execute`.**

---

## Quick start

```bash
# 0) If the cameras are held by a stale process or wedged, re-enumerate them first
python reset_realsense.py

# 1) Dry run: print the target init pose without moving anything
python init_right.py

# 2) Move the right arm to the init pose and self-test the gripper
python init_right.py --execute

# 3) Dry run the policy loop: real state + real images are sent to the server,
#    but no action is ever written to the robot
python remote_acot_1_right.py \
  --model 1 --server-host1 localhost --server-port 8000 \
  --prompt "clean the desktop" --steps 20 --dump-obs

# 4) Deploy for real (slow settings live in the wrapper script)
bash execute_right.sh
```

Step 3 writes each observation to `obs_dump/` when `--dump-obs` is given — check that the images look sane and
that the state vector matches the physical robot before you ever add `--execute`.

Press `Ctrl-C` at any time; the motion is stopped in a `finally` block.

---

## How it works

```mermaid
flowchart LR
    A["FR3 joints + gripper width"] --> C
    B["RealSense RGB"] --> C
    C["client: build obs"] -->|WebSocket| D["policy server"]
    D -->|"action chunk (T x D)"| E["clamp to joint limits<br/>velocity cap"]
    E --> F["JointWaypointMotion"]
    F --> G["FR3"]
    E --> H["gripper thread<br/>(move on 0/1 transition)"]
```

### Data contract

| Configuration | State / action layout | Camera keys |
| --- | --- | --- |
| Dual-arm | 16-D `[left J0..J6, left grip, right J0..J6, right grip]` | `top`, `left`, `right` |
| Single-arm | 8-D `[J0..J6, grip]` | `top`, `right` |

Joint values are absolute radians; the gripper channel is binary (`0` = open, `1` = closed) and is thresholded
by `--grasp-thresh`. Passing `--service pi05` renames the camera keys to `cam_high` / `cam_left_wrist` /
`cam_right_wrist` for pi0-style servers.

The gripper runs in its own thread and is only commanded on a 0↔1 transition, because `move_async` blocks for
roughly a second and must not be called every frame.

### Execution loop

Each returned chunk is downsampled every `--exec-every` frames into waypoints. Waypoint velocities are scaled so
the whole vector stays within `--dynamics` × the joint velocity limit, with an extra `--vel-margin` safety
factor, and the chunk is dispatched as a single asynchronous `JointWaypointMotion` — no braking between points.
The next inference is issued while the current motion is still running, so latency is hidden by motion time.

### Real-Time Chunking (`remote_acot_1_right_rtc.py`)

RTC removes the remaining stop at chunk boundaries: the full chunk is sent as a "runway", the next inference
starts while the arm is still moving, and at frame `--rtc-exec-frames` the new chunk overrides the old one while
the arm is still at full speed. The old chunk's zero-velocity endpoint sits at the far end of the runway and is
normally never reached.

To keep the two chunks in the same coordinate frame, the client feeds the server's `raw_actions` (model space)
back as the prefix, zero-padded to a fixed length — a varying prefix length would retrigger JIT compilation on
the server and blow the switching budget.

Key constraints:

- `--rtc-exec-frames` must be a multiple of `--exec-every` (switching only happens at waypoint boundaries).
- One inference must finish within the switching period: `rtc_exec_frames × exec_every / hz`.
- `--rtc-blend-frames` must be greater than zero, otherwise the two chunks are stitched with a hard step.

With `--hz 35 --exec-every 5 --rtc-exec-frames 15`, the switching period is ~429 ms, so inference must stay
below that. The client prints an `overrun` count when it does not.

---

## Safety notes

- **Nothing moves without `--execute`.** Keep it off until the dry-run logs look correct.
- **Init poses are site-specific.** Re-record them before use; a wrong pose is a collision.
- `--compliant` lowers joint impedance and raises the collision thresholds so the arm yields on table contact
  instead of tripping a reflex. It makes contact safer, not free — start slow (`--dynamics 0.15`).
- Fatal reflexes (real collision, torque/force violation, e-stop) raise a `SafetyStop` and stop the motion.
  Recoverable glitches are retried up to `--max-recover` times.
- `home_gripper.py --execute` runs a full-stroke homing: it will crush whatever the gripper is holding. It
  refuses to run on a grasped object unless you pass `--force-when-grasped`.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `libfranka: incompatible library version` / realtime warnings | The scripts pass `RealtimeConfig.Ignore` where needed, since a `PREEMPT_RT` kernel that does not expose `/sys/kernel/realtime` is misdetected as non-realtime. |
| RealSense frame timeout, or a camera never opens | `python reset_realsense.py` — it kills whoever still holds the video nodes and hardware-resets the cameras. |
| The arm lags behind the commanded trajectory | The diagnostics print `via/cap_max`; a value above 1 means the waypoint builder is throttling. Raise `--dynamics` / `--vel-margin`. |
| Gripper stuck at the hard limit or reporting a drifted stroke | `python home_gripper.py --execute --host <gripper ip>` (or `init_right.py --execute --homing`). |
| Requests never reach a locally running server | `--model 0` ignores `--server-port` and talks to `--server-host0`. Use `--model 1 --server-host1 localhost --server-port 8000`. |
| The arm moves but the behaviour is nonsense | Check that the client's state dimensionality matches the server's: a 16-D client against a single-arm server fails silently. |

---

## License

Released under the [MIT License](LICENSE).
