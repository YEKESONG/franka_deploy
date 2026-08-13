# franka_deploy

[English](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20PREEMPT__RT-lightgrey.svg)](https://frankaemika.github.io/docs/installation_linux.html)

在 **Franka Research 3 (FR3)** 机械臂上部署 **视觉-语言-动作（VLA）模型** 的机器人端脚本。

模型本身跑在远端推理服务器上（[openpi](https://github.com/Physical-Intelligence/openpi) 形式的 WebSocket
policy server）。本仓库是**客户端**：读取真机状态与 RealSense 图像，发给服务端，再把返回的 action chunk
通过 [franky](https://github.com/TimSchneider42/franky) / libfranka 下发到机械臂——并在其上叠加限速、
关节限位钳制、碰撞反射与柔顺模式。

> ⚠️ **这些代码会驱动真实机械臂。** 所有脚本默认都是 dry-run，只有显式传入 `--execute` 才会真正动作。
> 全程把使能开关 / 急停放在手边。

---

## 特性

- **两套硬件配置** —— 双臂（16 维 state/action、三路相机）与单臂（8 维、两路相机）。
- **实时分块（RTC）** —— 推理与运动重叠执行，chunk 边界不停顿（`remote_acot_1_right_rtc.py`）。
- **平滑的 chunk 执行** —— 一个 chunk 降采样后打包成单条 `JointWaypointMotion`，逐点带 via 速度，点间不刹车。
- **多层安全** —— 关节限位钳制、按余量缩放的逐关节限速、致命反射检测（碰撞 / 超力 / 急停）触发干净停机，
  以及可选柔顺模式（降低关节阻抗 + 抬高碰撞阈值）。
- **调试与维护工具** —— 归位、夹爪解卡、RealSense 复位、数据集回放、obs 落盘离线核对。

---

## 仓库结构

| 文件 | 用途 |
| --- | --- |
| `remote_acot_1.py` | 双臂在线部署；同时是公共库：相机、路点构造、限速、安全检测都在这里。 |
| `remote_acot_1_right.py` | 单臂（右臂）在线部署，复用 `remote_acot_1.py` 的实现。 |
| `remote_acot_1_right_rtc.py` | 单臂 **RTC 版**部署，没有非 RTC 路径。 |
| `execute.sh` / `execute_right.sh` / `execute_right_rtc.sh` | 上述三个客户端的启动封装，已填好调好的参数，按需改。 |
| `init.py` | 双臂归位到记录的初始位姿，并做夹爪自检。 |
| `init_right.py` | 同上，仅右臂；手臂与夹爪并行归位。 |
| `home_gripper.py` | 最小夹爪 homing 工具（解开顶死在硬限位的夹爪），只连夹爪不动臂。 |
| `reset_realsense.py` | 杀掉仍占用 RealSense 视频节点的进程，再对相机做 hardware reset 并等待重新枚举。 |
| `replay_dataset.py` | 把 LeRobot episode 的 action 序列回放到真实双臂（不连模型、不连相机）。 |
| `replay_wuji_vr_dataset.py` | 回放 Wuji VR LeRobot 数据集：右 FR3（link8 位姿）+ 20 自由度 Wuji 手，跨两个 Docker 容器编排。 |

> 源码注释与命令行帮助均为中文。

---

## 环境要求

### 硬件

- 1~2 台 Franka Research 3 机械臂 + Franka Hand 夹爪，控制机可通过机器人网络访问。
- 2~3 台 Intel RealSense 相机（一路俯视 + 每臂一路腕部相机）。
- 控制机运行实时内核（`PREEMPT_RT`），参见
  [Franka 安装文档](https://frankaemika.github.io/docs/installation_linux.html)。

### 软件

| 依赖 | 说明 |
| --- | --- |
| Python | 3.10 或 3.11 |
| [`franky`](https://github.com/TimSchneider42/franky) | libfranka 的 Python 绑定（`pip install franky-control`） |
| [`openpi-client`](https://github.com/Physical-Intelligence/openpi) | 用其 `WebsocketClientPolicy` 与 policy server 通信 |
| `pyrealsense2` | RealSense 彩色流 |
| `numpy`、`opencv-python` | 数组处理与图像缩放 |

```bash
python -m pip install numpy opencv-python pyrealsense2 franky-control
# openpi-client：从 openpi 仓库的 packages/openpi-client 安装
```

另外需要一个已启动的 policy server。`--model 0` 连 `--server-host0`，走 WebSocket 默认端口（80，即反向代理后面），
此时 `--server-port` 被忽略；`--model 1` 连 `--server-host1:--server-port`，服务端起在本机时用这个，
例如 `--model 1 --server-host1 localhost --server-port 8000`。

---

## 按自己的环境配置

所有与现场相关的值都是普通的命令行默认值，可在命令行覆盖，也可以直接改默认值：

| 参数 | 本仓库默认值 | 应改成 |
| --- | --- | --- |
| `--left-host` / `--right-host` | `172.16.0.3` / `172.16.0.2` | 你的机械臂 IP（需已开启 FCI） |
| `--top-cam` / `--left-cam` / `--right-cam` | RealSense 序列号 | `rs-enumerate-devices` 打印出的序列号 |
| `--server-host0` | `policy-server.example.com` | **占位符——改成你自己的 policy server 域名** |
| `--server-host1` / `--server-port` | `172.16.0.1` / `8000` | 直连 IP/端口时的 policy server 地址 |
| `--init-parquet` | 一个 `~/lerobot_data/...` 路径 | 用于确定起始位姿的 LeRobot episode |
| `--prompt` | `clean the desktop` | 你的任务语言指令 |

初始关节位姿（`init.py` / `init_right.py` 里的 `LEFT_INIT_Q` / `RIGHT_INIT_Q`，以及
`remote_acot_1.py` 里对应的 `HOME_Q_BY_HOST`）是在某一套具体工位上录的。
**在自己的工位上跑 `--execute` 之前，务必重新录制这些位姿。**

---

## 快速开始

```bash
# 0) 相机被残留进程占用或卡住时，先复位
python reset_realsense.py

# 1) dry-run：只打印目标初始位姿，不动
python init_right.py

# 2) 右臂归位到初始位姿并做夹爪自检
python init_right.py --execute

# 3) 空跑推理闭环：真机 state + 真实图像会发给服务端，但不下发任何动作
python remote_acot_1_right.py \
  --model 1 --server-host1 localhost --server-port 8000 \
  --prompt "clean the desktop" --steps 20 --dump-obs

# 4) 真机部署（慢速参数写在封装脚本里）
bash execute_right.sh
```

第 3 步加 `--dump-obs` 会把每次推理的 obs 落盘到 `obs_dump/`。在加 `--execute` 之前，
先确认图像正常、state 向量与真机姿态一致。

任何时候按 `Ctrl-C` 都可以停止，运动会在 `finally` 中被 stop 掉。

---

## 工作原理

```mermaid
flowchart LR
    A["FR3 关节 + 夹爪宽度"] --> C
    B["RealSense RGB"] --> C
    C["客户端：构造 obs"] -->|WebSocket| D["policy server"]
    D -->|"action chunk (T x D)"| E["关节限位钳制<br/>速度上限缩放"]
    E --> F["JointWaypointMotion"]
    F --> G["FR3"]
    E --> H["夹爪线程<br/>（仅 0/1 跳变时下发）"]
```

### 数据约定

| 配置 | state / action 布局 | 图像键 |
| --- | --- | --- |
| 双臂 | 16 维 `[左 J0..J6, 左夹爪, 右 J0..J6, 右夹爪]` | `top`、`left`、`right` |
| 单臂 | 8 维 `[J0..J6, 夹爪]` | `top`、`right` |

关节量为绝对弧度；夹爪通道是二值（`0`=张开，`1`=闭合），由 `--grasp-thresh` 阈值化。
传 `--service pi05` 会把图像键改成 `cam_high` / `cam_left_wrist` / `cam_right_wrist`，以适配 pi0 系服务端。

夹爪在独立线程里执行，且只在 0↔1 跳变时下发命令——`move_async` 会阻塞约 1 秒，不能每帧调用。

### 执行循环

每个返回的 chunk 按 `--exec-every` 降采样成路点；路点速度整体缩放到 `--dynamics` × 关节速度上限之内，
再乘一个 `--vel-margin` 安全系数，然后作为**一条**异步 `JointWaypointMotion` 下发——点间不刹车。
当前段还在运动时就发起下一次推理，推理延迟被运动时间覆盖。

### 实时分块 RTC（`remote_acot_1_right_rtc.py`）

RTC 进一步消除 chunk 边界的停顿：把整段路点作为"跑道"下发，运动期间就发起下一次推理，
到第 `--rtc-exec-frames` 帧时用新段覆盖旧段，此时机械臂仍处于速度饱满区。
旧段末点（速度为 0）落在跑道尾端，正常情况下永远执行不到。

为保证前后两段在同一坐标系，客户端把服务端返回的 `raw_actions`（模型空间）作为 prefix 回传，
并**零填充到定长**——prefix 长度一变就会触发服务端 JIT 重编译，直接打爆切换预算。

关键约束：

- `--rtc-exec-frames` 必须是 `--exec-every` 的整数倍（切换只能发生在路点边界）。
- 单次推理必须在切换周期内完成：`rtc_exec_frames × exec_every / hz`。
- `--rtc-blend-frames` 必须大于 0，否则拼接处会变成硬阶跃。

以 `--hz 35 --exec-every 5 --rtc-exec-frames 15` 为例，切换周期约 429 ms，推理必须快于这个值；
超时时客户端会打印 `overrun` 计数。

---

## 安全须知

- **不加 `--execute` 就不会动。** dry-run 日志确认无误前不要打开它。
- **初始位姿与工位强相关。** 用之前必须重录，位姿错了就是撞。
- `--compliant` 会降低关节阻抗、抬高碰撞阈值，让手臂碰到桌面时让位而不是直接报红灯。
  它让接触更安全，但不等于没有风险——请从慢速开始（`--dynamics 0.15`）。
- 致命反射（真实碰撞、超力矩/超力、急停）会抛出 `SafetyStop` 并停机；
  可恢复的瞬时故障最多自动 recover `--max-recover` 次。
- `home_gripper.py --execute` 会做全行程 homing，正夹着的物体会被压坏。
  检测到 `is_grasped` 时默认跳过，确认无物体后才用 `--force-when-grasped` 强制。

---

## 常见问题

| 现象 | 处理 |
| --- | --- |
| `libfranka` 实时性告警 / 误判非实时内核 | 脚本已在需要处传 `RealtimeConfig.Ignore`：`PREEMPT_RT` 内核若未暴露 `/sys/kernel/realtime` 会被误判为非实时。 |
| RealSense 取帧超时，或相机打不开 | `python reset_realsense.py`——杀掉占用视频节点的进程并对相机做 hardware reset。 |
| 机械臂跟不上下发轨迹、明显滞后 | 看诊断打印的 `via/cap_max`，大于 1 说明路点构造在压速，调大 `--dynamics` / `--vel-margin`。 |
| 夹爪顶死在硬限位或满程漂移 | `python home_gripper.py --execute --host <夹爪 IP>`（或 `init_right.py --execute --homing`）。 |
| 请求打不到本机的服务端 | `--model 0` 会忽略 `--server-port` 直连 `--server-host0`；本机服务端要用 `--model 1 --server-host1 localhost --server-port 8000`。 |
| 手臂在动但行为完全不对 | 核对客户端与服务端的 state 维度是否一致：16 维客户端喂给单臂服务端不会报错，只会静默跑飞。 |

---

## 许可证

基于 [MIT License](LICENSE) 发布。
