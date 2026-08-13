#!/usr/bin/env python3
"""单臂在线 VLA 部署（RTC 版）：仅控制 172.16.0.3 及其夹爪。

硬件/数据约定沿用 remote_acot_1.py：
  - 机械臂和夹爪：172.16.0.3（模型 left 通道）
  - 图像：top=349522071247 + right=260322279398（两路）
  - state/action：8 维 [J0..J6, grip]

本版为 **RTC (Real-Time Chunking) 专用**，没有非 RTC 路径。核心流程：

  ① 下发**全长**路点作为"跑道"，不 join_motion；
  ② 当前段还在跑的时候就发起下一次推理（推理延迟被运动时间覆盖）；
  ③ 到第 switch_frame 帧时用新段 move() 覆盖旧段，机器人在速度饱满区被接管。
     旧段末点 v=0 落在跑道尾端，正常情况下永远执行不到 → 全程不减速、不停顿。

服务端三段权重结构（必须满足 delay < execution_horizon）：

    frame:  0 ...... delay ......... horizon ...... T
    权重:   1.0 1.0 1.0  0.8 0.5 0.2   0     0
            ├─硬锁(已执行)─┤├─软融合区─┤├──自由重规划──┤

  - inference_delay   = 从本次 obs 到新段生效会过去多少帧 → 这段必须硬锁成旧轨迹
  - execution_horizon = 软融合区右边界，越过它模型完全自由
  若 delay == horizon，融合区宽度为 0，拼接处会变成硬阶跃 → 必须 blend > 0。

两个易混概念（务必区分）：
  - prev_start : 上一轮 send_chunk 实际使用的起始帧，决定 prefix 从哪里切；
  - pred_delay : 对"从本次 obs 到被覆盖会过多少帧"的预测，上报为 inference_delay。
  稳态下两者都等于 switch_frame，但首轮(=0)和 overrun 之后并不相等。

prefix 必须用服务端返回的 `raw_actions`（模型空间/归一化）而不是 `actions`
（后者经过 post_process 截断/反归一化），否则与新 chunk 不在同一坐标系。
prefix 长度必须**零填充到定长**：服务端拿 prev_action_chunk 的静态 shape 参与
clamp，长度一变就触发 JIT 重编译（数十秒）→ overrun → 长度再变 → 雪崩。

切换只能发生在路点边界，故 switch_frame 必须是 exec_every 的整数倍。
"""

import argparse
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from franky import Gripper
from franky import JointMotion
from franky import JointState
from franky import JointWaypointMotion
from franky import ReferenceType
from franky import Robot
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# 直接复用已完善双臂版中的相机、路点、限速和安全检测实现。
from remote_acot_1 import HOME_Q_BY_HOST
from remote_acot_1 import JOINT_LOWER
from remote_acot_1 import JOINT_UPPER
from remote_acot_1 import SafetyStop
from remote_acot_1 import build_waypoints
from remote_acot_1 import diag_waypoints
from remote_acot_1 import fatal_reflex
from remote_acot_1 import img
from remote_acot_1 import load_init_state
from remote_acot_1 import open_cam
from remote_acot_1 import vel_cap


ARM_HOST = "172.16.0.3"
MODEL_ARM_SLICE = slice(0, 7)
MODEL_GRIPPER_INDEX = 7


def busy_wait(seconds, spin=0.002):
    """sleep 让出 CPU + 末段短自旋保精度。

    RTC 主循环里这是唯一的节拍来源，纯自旋会吃满一个核并和推理线程抢 GIL；
    纯 sleep 又有毫秒级抖动，所以最后 spin 秒改自旋。
    """
    if seconds <= 0:
        return
    end = time.perf_counter() + seconds
    coarse = seconds - spin
    if coarse > 0:
        time.sleep(coarse)
    while time.perf_counter() < end:
        pass


class GripperWorker:
    """后台夹爪线程：只保留最新目标，主线程永不阻塞。

    grasp_async/move_async 在 franky 里会阻塞约 1s，远超 RTC 切换周期
    （默认 15 帧 / 35Hz ≈ 430ms），在主线程调用必然拖垮时序。
    """

    def __init__(self, gripper, args, name="L", on_sent=None):
        self.gripper = gripper
        self.args = args
        self.name = name
        self.on_sent = on_sent
        self._target = None       # 待执行目标（None = 无新目标）
        self._last = None         # 已下发的目标
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"gripper-{name}")
        self._thread.start()

    def prime(self, state01):
        """归位后设定初始已知状态，避免第一轮重复下发一次同值动作。"""
        if state01 is None:
            return
        with self._lock:
            self._last = int(state01)

    def submit(self, state01):
        """非阻塞提交目标。只保留最新值：中间被跳过的状态本来也已经过期。"""
        val = int(state01)
        with self._lock:
            if val == self._last:
                return
            self._target = val
        self._wake.set()

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(0.1)
            self._wake.clear()
            if self._stop.is_set():
                return
            with self._lock:
                val = self._target
                self._target = None
            if val is None:
                continue
            try:
                if val == 1:
                    self.gripper.grasp_async(0.0, self.args.gripper_speed,
                                             self.args.grasp_force, 0.005,
                                             self.args.gripper_max_width)
                    act = "抓取"
                else:
                    self.gripper.move_async(self.args.gripper_open_width,
                                            self.args.gripper_speed)
                    act = "张开"
                with self._lock:
                    self._last = val
                if self.on_sent is not None:
                    self.on_sent(self.name)
                print(f"[{self.name}] 夹爪{act}(async 已提交)")
            except Exception as exc:
                # 不更新 _last，下一轮 submit 同值时会重试
                print(f"[{self.name}] 夹爪下发失败，下轮重试: "
                      f"{type(exc).__name__}: {exc}")

    def stop(self):
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1.0)


def open_single_arm_cameras(args):
    """仅打开数据采集时的 top + right 两路相机。"""
    keys = ("cam_high", "cam_right_wrist") if args.service == "pi05" else ("top", "right")
    caps = {}
    try:
        caps[keys[0]] = open_cam(args.top_cam, args.cam_width, args.cam_height, args.cam_fps)
        caps[keys[1]] = open_cam(args.right_cam, args.cam_width, args.cam_height, args.cam_fps)
        return caps
    except Exception:
        for cap in caps.values():
            cap.release()
        raise


def single_arm_qpos(robot, gripper_width, gripper_max_width):
    """组装 8 维单臂 state：[J0..J6, grip]，夹爪 0=张开、1=闭合。"""
    q = np.asarray(robot.current_joint_state.position, dtype=np.float64).reshape(-1)[:7]
    if q.size != 7:
        raise RuntimeError(f"172.16.0.3 关节状态维度异常: {q.size}")
    grip = float(np.clip(1.0 - gripper_width / gripper_max_width, 0.0, 1.0))
    return np.r_[q, grip].astype(np.float64)


def dump_obs(obs, actions=None, out_dir="obs_dump_left"):
    """保存单臂部署的两路图像、8 维 state 和模型 action，供离线核对。"""
    os.makedirs(out_dir, exist_ok=True)
    tag = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    rgbs = []
    for name, image in obs["images"].items():
        rgb = np.asarray(image)
        if rgb.ndim == 3 and rgb.shape[0] == 3:
            rgb = np.transpose(rgb, (1, 2, 0))
        rgbs.append(rgb)
        cv2.imwrite(
            os.path.join(out_dir, f"{tag}_{name}.png"),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        )
    if rgbs:
        combo = cv2.cvtColor(np.concatenate(rgbs, axis=1), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out_dir, f"{tag}_combo.png"), combo)

    state = np.asarray(obs["state"], dtype=np.float64)
    lines = [
        f"prompt: {obs.get('prompt')}",
        f"images: {list(obs['images'].keys())}  shape={rgbs[0].shape if rgbs else None}",
        f"state[8] = {np.array2string(state, precision=4, separator=', ')}",
        f"L/172.16.0.3 joints = {np.round(state[0:7], 4).tolist()}",
        f"L gripper          = {state[7]:.4f}",
    ]
    if "inference_delay" in obs:
        lines.append(f"rtc: inference_delay={obs['inference_delay']} "
                     f"execution_horizon={obs.get('execution_horizon')} "
                     f"prefix={np.asarray(obs['prev_action_chunk']).shape}")
    if actions is not None:
        action = np.asarray(actions, dtype=np.float64)
        np.save(os.path.join(out_dir, f"{tag}_actions.npy"), action)
        lines += [
            "",
            f"--- actions {action.shape} (只执行 [0:8]) ---",
            f"first active = {np.round(action[0, 0:7], 4).tolist()} grip={action[0, 7]:.3f}",
            f"last active  = {np.round(action[-1, 0:7], 4).tolist()} grip={action[-1, 7]:.3f}",
            f"active grip sequence = {np.round(action[:, 7], 3).tolist()}",
        ]
    with open(os.path.join(out_dir, f"{tag}_state.txt"), "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[dump] -> {out_dir}/{tag}_*  state={np.round(state, 3).tolist()}")
    return tag


def _move_one(robot, target_q, dynamics, timeout):
    """单臂同步到绝对关节目标；速度由 robot.relative_dynamics_factor 控制。"""
    target_q = np.asarray(target_q, dtype=np.float64)
    target_q = np.clip(target_q, JOINT_LOWER, JOINT_UPPER)
    robot.relative_dynamics_factor = dynamics
    robot.move(JointMotion(JointState(target_q), ReferenceType.Absolute), asynchronous=True)
    done = robot.join_motion(timeout)
    if not done:
        print(f"[init] !! 172.16.0.3 归位未在 {timeout}s 内完成")


def goto_init(robot, gripper, init_state, args):
    """两段式单臂归位：先张开夹爪并回 host 对应安全 home，再到数据集 left 初始位姿。"""
    try:
        held = bool(gripper.state.is_grasped)
    except Exception as exc:
        held = False
        print(f"[init] L 夹爪读 is_grasped 失败，按未夹住处理: {type(exc).__name__}: {exc}")
    print(f"[init] L/172.16.0.3 夹爪 is_grasped={held}")
    gripper.move(args.gripper_open_width, args.gripper_speed)

    home_q = HOME_Q_BY_HOST.get(args.left_host)
    if home_q is None:
        print(f"[init] !! 未知 host={args.left_host} 的 home，跳过安全 home 直奔数据集位姿")
    else:
        print("[init] ① 172.16.0.3 回安全 home")
        _move_one(robot, home_q, args.init_dynamics, args.timeout)

    print("[init] ② 172.16.0.3 去数据集 left 起始位姿")
    _move_one(robot, init_state[0:7], args.init_dynamics, args.timeout)
    grip = float(np.clip(init_state[7], 0.0, 1.0))
    if held:
        print(f"[init] L 夹爪启动时已夹物 → 保持张开，跳过数据集宽度({grip:.2f})")
    else:
        width = float(
            np.clip(
                (1.0 - grip) * args.gripper_max_width,
                args.gripper_min_width,
                args.gripper_open_width,
            )
        )
        gripper.move(width, args.gripper_speed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="仅控制 172.16.0.3（模型 left/action[0:8]）的单臂 RTC 真机部署"
    )
    parser.add_argument("--server-host0", default="policy-server.example.com")
    parser.add_argument("--server-host1", default="172.16.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--left-host", default=ARM_HOST, help="唯一会连接/控制的机械臂 IP")
    parser.add_argument("--left-gripper-host", default=ARM_HOST, help="唯一会连接/控制的夹爪 IP")
    parser.add_argument("--top-cam", default="349522071247")
    parser.add_argument("--right-cam", default="260322279398")
    parser.add_argument("--cam-width", type=int, default=640)
    parser.add_argument("--cam-height", type=int, default=480)
    parser.add_argument("--cam-fps", type=int, default=15)
    parser.add_argument(
        "--service",
        choices=["acot", "pi05"],
        default="acot",
        help="acot: HWC + top/right；pi05: CHW + cam_high/cam_right_wrist",
    )
    parser.add_argument("--prompt", default="clean the desktop")
    parser.add_argument("--hz", type=float, default=35.0)
    parser.add_argument("--steps", type=int, default=0, help="执行多少个 chunk(0=无限，Ctrl-C 停)")
    parser.add_argument("--actions-per-query", type=int, default=30,
                        help="下发跑道长度(帧)。必须 > rtc-exec-frames，否则没有跑道余量")
    parser.add_argument("--exec-every", type=int, default=5,
                        help="每 N 帧取一个路点下发。RTC 下切换只能落在路点边界")
    parser.add_argument("--rtc-exec-frames", type=int, default=15,
                        help="切换周期(帧)：第几帧用新段覆盖旧段。必须是 exec-every 的整数倍，"
                             "且 > 单次推理耗时对应帧数，否则每轮 overrun")
    parser.add_argument("--rtc-blend-frames", type=int, default=10,
                        help="软融合区宽度(帧)，即 execution_horizon - inference_delay。"
                             "必须 > 0，否则拼接处退化成硬阶跃")
    parser.add_argument("--gripper-max-width", type=float, default=0.08)
    parser.add_argument("--gripper-open-width", type=float, default=0.078)
    parser.add_argument("--gripper-min-width", type=float, default=0.005)
    parser.add_argument("--gripper-speed", type=float, default=0.1)
    parser.add_argument("--grasp-force", type=float, default=0.3)
    parser.add_argument("--grasp-thresh", type=float, default=0.3)
    parser.add_argument("--dynamics", type=float, default=0.2)
    parser.add_argument("--vel-margin", type=float, default=0.4)
    parser.add_argument("--execute", action="store_true", help="真机执行（默认只推理，不下发动作）")
    parser.add_argument("--dump-obs", action="store_true")
    parser.add_argument("--model", type=int, default=0)
    parser.add_argument(
        "--init-parquet",
        default="~/lerobot_data/clean_the_desktop_1_v21/fr3_gello_dual_arm/"
        "clean_the_desktop_1/data/chunk-000/episode_000000.parquet",
    )
    parser.add_argument("--init-frames", type=int, default=5)
    parser.add_argument("--init-dynamics", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--max-recover", type=int, default=1)
    parser.add_argument("--skip-init", action="store_true")
    parser.add_argument("--compliant", action="store_true")
    parser.add_argument(
        "--joint-stiffness",
        type=float,
        nargs=7,
        default=[1500, 1500, 1500, 1000, 800, 600, 400],
    )
    parser.add_argument(
        "--collision-torque",
        type=float,
        nargs=7,
        default=[40, 40, 38, 38, 30, 25, 20],
    )
    parser.add_argument(
        "--collision-force",
        type=float,
        nargs=6,
        default=[40, 40, 40, 40, 40, 40],
    )
    args = parser.parse_args()
    if args.hz <= 0 or args.actions_per_query <= 0 or args.exec_every <= 0:
        parser.error("--hz、--actions-per-query 和 --exec-every 必须 > 0")
    if args.gripper_max_width <= 0:
        parser.error("--gripper-max-width 必须 > 0")
    # 切换只能发生在路点边界: switch_frame 必须落在 range(start, N, exec_every) 上
    if args.rtc_exec_frames % args.exec_every != 0:
        parser.error(f"--rtc-exec-frames({args.rtc_exec_frames}) 必须能被 "
                     f"--exec-every({args.exec_every}) 整除，否则切换点落不到路点上")
    if args.rtc_exec_frames >= args.actions_per_query:
        parser.error(f"--rtc-exec-frames({args.rtc_exec_frames}) 必须 < "
                     f"--actions-per-query({args.actions_per_query})，"
                     f"否则没有跑道余量，每轮都会跑到 v=0 末点而停顿")
    if args.rtc_blend_frames <= 0:
        parser.error(f"--rtc-blend-frames({args.rtc_blend_frames}) 必须 > 0，"
                     f"否则 execution_horizon == inference_delay，融合区零宽")
    return args


def main():
    args = parse_args()

    # 注意: model 0 走反向代理，故意不传端口(WebsocketClientPolicy 会走 80)
    if args.model == 0:
        client = WebsocketClientPolicy(args.server_host0)
    else:
        client = WebsocketClientPolicy(args.server_host1, args.server_port)

    print(f"[mapping] model state/action[0:8] -> robot {args.left_host}; no inactive arm")
    robot = Robot(args.left_host)
    gripper = Gripper(args.left_gripper_host or args.left_host)
    robot.recover_from_errors()
    robot.relative_dynamics_factor = args.dynamics

    if args.compliant and args.execute:
        try:
            robot.set_joint_impedance(list(args.joint_stiffness))
            robot.set_collision_behavior(list(args.collision_torque), list(args.collision_force))
            print(
                f"[compliant] L 关节刚度={args.joint_stiffness} "
                f"力矩阈值={args.collision_torque} 力阈值={args.collision_force}"
            )
        except Exception as exc:
            print(f"[compliant] L 设置失败: {type(exc).__name__}: {exc}")

    caps = open_single_arm_cameras(args)
    cam_pool = ThreadPoolExecutor(max_workers=len(caps))

    init_state = None
    if not args.skip_init:
        init_state = load_init_state(args.init_parquet, args.init_frames)
        if np.asarray(init_state).size < 8:
            raise RuntimeError(f"初始 state 至少需要 8 维，实际 {np.asarray(init_state).size}")
        print(
            f"[init] L 目标={np.round(init_state[0:7], 3).tolist()} "
            f"Lgrip={init_state[7]:.2f}"
        )
        if args.execute:
            goto_init(robot, gripper, init_state, args)
            robot.relative_dynamics_factor = args.dynamics
            print("[init] 172.16.0.3 归位完成")
        else:
            print("[init] 空跑（无 --execute）：只读目标不下发")

    dt = 1.0 / args.hz
    step_n = args.exec_every
    period = step_n * dt
    switch_frame = args.rtc_exec_frames
    cap = vel_cap(robot, args.dynamics, args.vel_margin)
    gripper_width_cache = None
    gripper_width_dirty = True
    if init_state is not None:
        last_grip = int(round(float(np.clip(init_state[7], 0.0, 1.0))))
    else:
        # --skip-init 没有数据集初值：直接读真实夹爪宽度反推 0/1 作为已知态。
        # 否则 last_grip=None → 第一轮必然被判成跳变，白下发一次同值 grasp/move
        # (异步 ~1s)，切换周期只有 429ms，等于开局就吃一次时序抖动。
        # 判定阈值与 send_chunk 保持同一个 grasp_thresh，避免两套口径互相抵消。
        last_grip = None
        try:
            gripper_width_cache = gripper.width
            gripper_width_dirty = False
            grip01 = float(np.clip(1.0 - gripper_width_cache / args.gripper_max_width, 0.0, 1.0))
            last_grip = 1 if grip01 >= args.grasp_thresh else 0
            print(f"[init] --skip-init: 实测夹爪宽度={gripper_width_cache:.4f}m "
                  f"grip01={grip01:.3f} -> 初始态={last_grip}")
        except Exception as exc:
            print(f"[init] --skip-init: 读夹爪宽度失败，首轮会多下发一次夹爪指令: "
                  f"{type(exc).__name__}: {exc}")

    # 夹爪必须异步: grasp_async/move_async 阻塞约 1s，会拖垮 RTC 切换时序
    grip_worker = None
    if args.execute:
        def _mark_dirty(_name):
            nonlocal gripper_width_dirty
            gripper_width_dirty = True

        grip_worker = GripperWorker(gripper, args, "L", on_sent=_mark_dirty)
        grip_worker.prime(last_grip)   # 归位已置到已知状态，避免第一轮重复下发

    print(f"路点间隔 period={period:.3f}s | via 速度上限 L={np.round(cap, 2)} rad/s")
    print(f"RTC: 跑道 {args.actions_per_query} 帧, 第 {switch_frame} 帧 "
          f"({switch_frame // step_n} 个路点, {switch_frame * dt * 1000:.0f}ms) 处覆盖切换; "
          f"硬锁 [0,{switch_frame}) 融合 [{switch_frame},{switch_frame + args.rtc_blend_frames}) "
          f"自由 [{switch_frame + args.rtc_blend_frames},{args.actions_per_query}); "
          f"推理预算 < {switch_frame * dt * 1000:.0f}ms")

    # raw_actions 缺失只告警一次，避免每轮刷屏
    warned_no_raw = False

    def read_state():
        nonlocal gripper_width_cache, gripper_width_dirty
        if gripper_width_dirty or gripper_width_cache is None:
            gripper_width_cache = gripper.width
            gripper_width_dirty = False
        return single_arm_qpos(robot, gripper_width_cache, args.gripper_max_width)

    def infer_chunk(prev_chunk=None, delay=0, exec_horizon=None):
        """返回 (执行用 chunk[:, :8], 模型空间原始 chunk, 本次 infer 耗时秒)。

        prev_chunk 必须是上一次返回的 `raw_actions`(模型空间/归一化)的未执行尾部；
        用 outputs["actions"] 会因 post_process 截断/覆写而与模型空间失配。
        """
        nonlocal warned_no_raw
        start = time.perf_counter()
        try:
            vmax = float(np.abs(robot.current_joint_state.velocity).max())
        except Exception:
            vmax = float("nan")
        state = read_state()
        futures = {
            key: cam_pool.submit(img, cap_obj, args.service == "pi05")
            for key, cap_obj in caps.items()
        }
        images = {key: future.result() for key, future in futures.items()}
        camera_done = time.perf_counter()
        obs = {"images": images, "state": state, "prompt": args.prompt}
        if prev_chunk is not None and len(prev_chunk) > 0:
            obs["prev_action_chunk"] = np.asarray(prev_chunk, dtype=np.float32)
            obs["inference_delay"] = int(delay)
            if exec_horizon is not None:
                # 与客户端实际执行窗口对齐，避免服务端手配值不一致
                obs["execution_horizon"] = int(exec_horizon)
        output = client.infer(obs)
        infer_done = time.perf_counter()
        chunk = np.asarray(output["actions"], dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] < 8:
            raise RuntimeError(f"模型 actions 应为 (N,>=8)，实际 {chunk.shape}")
        chunk = chunk[:, :8]
        if not np.isfinite(chunk).all():
            raise SafetyStop("模型 active action[0:8] 含 NaN/Inf")
        if "raw_actions" in output:
            raw = np.asarray(output["raw_actions"], dtype=np.float64)
        else:
            # 无模型空间快照时只能退化用反归一化后的 actions，prefix 与新 chunk
            # 处于不同坐标系 → 引导无效。必须告警，否则 RTC 静默失效。
            if not warned_no_raw:
                print("[warn] 服务端未返回 raw_actions: prefix 将使用反归一化后的 "
                      "actions，与模型空间失配，RTC 引导实际无效。请升级服务端。")
                warned_no_raw = True
            raw = chunk
        if args.dump_obs:
            dump_obs(obs, chunk)
        infer_s = infer_done - camera_done
        print(
            f"new chunk {chunk.shape} | obs时臂速 L={vmax:.3f} rad/s "
            f"| 取像={1e3 * (camera_done - start):.0f}ms "
            f"infer_wall={1e3 * infer_s:.0f}ms "
            f"| server={output.get('server_timing')}"
        )
        return chunk, raw, infer_s

    def send_chunk(chunk, start=0):
        """下发路点，返回 (下发时刻, 实际起始帧, 路点数, 是否真的下发成功)。

        ok=False 表示 move 被拒（非致命 glitch，例如运动覆盖被拒）：新段并未生效，
        机器人仍在跑旧段。调用方**必须**据此保留旧的 prev_raw，不能把从未下发过的
        新 chunk 当成"已执行轨迹"去做下一轮 prefix，否则硬锁段会锁到错误轨迹上，
        比不用 RTC 更糟。

        start = 上一轮实际已执行帧数。chunk 的 frame 0 对应"读 obs 的时刻"，
        而本次下发发生在其后 start 帧处 —— 那 start 帧已被上一段执行掉，若仍从
        frame 0 下发会让机器人回退约 start*dt 秒的轨迹。
        实际执行窗口是 [start, start + switch_frame)，与下一轮
        prefix = raw[start:] 的时间原点自洽。下发 [start, 全长) 作跑道，
        末点 v=0 落在跑道尾端、被下一段覆盖前执行不到 → 全程不减速。

        实际起始帧可能因 chunk 短于 actions_per_query 而被 clamp，调用方必须用
        回传值作为下一轮 prefix 的切分点，否则时间原点错位。
        """
        nonlocal last_grip
        send_len = min(args.actions_per_query, len(chunk))
        start = min(max(int(start), 0), max(send_len - step_n, 0))
        indices = list(range(start, send_len, step_n))
        if not indices:
            raise SafetyStop("模型 chunk 太短，无可执行路点")
        points = chunk[indices]
        # 空跑(无 --execute)也要有时间基准，供主循环 RTC 计时使用
        t_send = time.perf_counter()
        ok = True
        if args.execute:
            segment = points[:, MODEL_ARM_SLICE]
            diag_waypoints("L/172.16.0.3", segment, period, cap,
                           robot.current_joint_state.position)
            # 夹爪取值帧：下发的是"跑道"，尾端那一帧在被覆盖前根本执行不到，用它会
            # 让夹爪提前约 1s 动作 → 必须取实际执行窗口末端 start+switch_frame-1。
            g_row = chunk[min(start + switch_frame - 1, len(chunk) - 1)]
            t_send = time.perf_counter()
            try:
                robot.move(
                    JointWaypointMotion(build_waypoints(segment, period, cap)),
                    asynchronous=True,
                )
            except Exception as exc:
                hit = fatal_reflex(robot)
                if hit:
                    raise SafetyStop(f"[L] 下发时检测到真实 reflex/碰撞: {hit}") from exc
                print(f"[L] override 失败（可恢复 glitch），跳过本次: "
                      f"{type(exc).__name__}: {exc}")
                ok = False

            # 臂没动就不要动夹爪：夹爪目标取自新段，而新段并未生效
            if ok:
                grip = 1 if float(g_row[MODEL_GRIPPER_INDEX]) >= args.grasp_thresh else 0
                if grip_worker is not None:
                    grip_worker.submit(grip)
                    last_grip = grip
        return t_send, start, len(points), ok

    def check_arm():
        """每轮开头的错误闸门：致命 → SafetyStop；可恢复 → recover 并返回 True。"""
        if not args.execute or not robot.has_errors:
            return False
        hit = fatal_reflex(robot)
        if hit:
            raise SafetyStop(f"[L] 真实 reflex/碰撞/急停: {hit}")
        print(f"[L] 可恢复错误 recover: {robot.state.current_errors}")
        robot.recover_from_errors()
        return True

    try:
        print(f"执行模式: RTC 异步覆盖, 切换周期={switch_frame * dt:.3f}s")
        step = 0
        overrun_n = 0
        consecutive_recover = 0

        chunk, raw, infer_s = infer_chunk()           # 初始段(无 prefix)
        t_send, prev_start, npts, ok = send_chunk(chunk, 0)
        # prev_raw 只记录**确实已下发**的那一段，它才是机器人真实在跑的轨迹
        prev_raw = raw if ok else None

        # prefix 上报的固定长度(取模型 chunk 全长)：服务端用 prev_action_chunk 的
        # 静态 shape 参与 clamp —— 长度一变就触发 JIT 重编译(数十秒)，进而 overrun、
        # prev_start 再变、再编译，形成正反馈雪崩。故必须零填充到定长。
        prefix_len = len(raw)
        pred_delay = switch_frame   # 对"从本次 obs 到被覆盖"帧数的预测

        while args.steps <= 0 or step < args.steps:
            cycle_start = time.perf_counter()
            if check_arm():
                consecutive_recover += 1
                if consecutive_recover > args.max_recover:
                    raise SafetyStop(
                        f"连续 {consecutive_recover} 轮可恢复错误"
                        f"(>{args.max_recover})，疑似持续异常"
                    )
            else:
                consecutive_recover = 0

            # 当前段异步执行中；期间预取下一段，infer 延迟被运动覆盖。
            # 时间原点: 本次 obs ≈ 上次下发时刻 → 对应 prev_raw 的 frame prev_start
            if prev_raw is None:
                # 上一轮 move 被拒: 不知道机器人正在跑的是哪一段(旧段已被推进到
                # 未知位置)，任何 prefix 都是错的 → 本轮不引导，等时间轴自然对齐
                prefix, delay, exec_horizon = None, 0, None
            else:
                tail = prev_raw[prev_start:]
                delay = min(pred_delay, max(len(tail) - 1, 0))
                exec_horizon = min(delay + args.rtc_blend_frames, len(tail))
                if len(tail) == 0 or exec_horizon <= delay:
                    # 旧段尾部耗尽，构造不出非零宽融合区 → 引导退化成硬阶跃，不如不用
                    print(f"[warn] prefix 长度 {len(tail)} 不足(delay={delay})，"
                          f"本轮退化为无引导推理")
                    prefix, delay, exec_horizon = None, 0, None
                else:
                    prefix = np.zeros((prefix_len, prev_raw.shape[1]), dtype=prev_raw.dtype)
                    n = min(len(tail), prefix_len)
                    prefix[:n] = tail[:n]

            chunk, raw, infer_s = infer_chunk(prefix, delay, exec_horizon)

            # 等到切换点(不 join_motion: 旧段还在跑，正是要在中途抢断)
            remain = (t_send + switch_frame * dt) - time.perf_counter()
            if remain > 0:
                busy_wait(remain)
                actual_delay = switch_frame
                pred_delay = switch_frame
            else:
                # 推理慢于预算 → 实际执行帧数 > switch_frame。按实测耗时向上取整到
                # 路点边界，既作本次下发起点，也作下一轮 delay 的预测值。
                elapsed_frames = (time.perf_counter() - t_send) / dt
                measured = int(math.ceil(elapsed_frames / step_n) * step_n)
                overrun_n += 1
                print(f"[warn] overrun {-remain * 1000:.0f}ms (第 {overrun_n} 次): "
                      f"实测已执行 {measured} 帧, 建议增大 --rtc-exec-frames 至 "
                      f"{int(math.ceil((infer_s / dt) / step_n) * step_n) + step_n} 或以上")
                if measured > args.actions_per_query - step_n:
                    # 旧段跑道已跑完(机器人可能已在末点 v=0 处停住)，RTC 连续性前提
                    # 被打破。重置时间轴: 从 frame 0 重新下发。
                    print("[warn] 旧段跑道耗尽，重置 RTC 时间轴(本次从 frame 0 下发)")
                    actual_delay = 0
                    pred_delay = switch_frame
                else:
                    actual_delay = measured
                    pred_delay = measured

            # 从 frame actual_delay 起下发: 新 chunk 的 frame 0 对应读 obs 的时刻，
            # 而此刻已过去 actual_delay 帧(被旧段执行掉了)，从 0 下发会导致回退。
            t_send, prev_start, npts, ok = send_chunk(chunk, actual_delay)
            # 只有真的下发成功，新段才成为"机器人正在跑的轨迹"
            prev_raw = raw if ok else None

            print(f"step {step} cycle={time.perf_counter() - cycle_start:.3f}s "
                  f"delay={prev_start} 路点={npts}{'' if ok else ' [未下发]'}")
            step += 1

    except SafetyStop as exc:
        print(f"\n!! 安全停机（真实碰撞/超力/超限/急停、持续异常或非法 action）: {exc}")
    except KeyboardInterrupt:
        print("\n[中断] Ctrl-C，安全停机")
    finally:
        if grip_worker is not None:
            grip_worker.stop()
        if args.execute:
            for device in (robot, gripper):
                try:
                    device.stop()
                except Exception as exc:
                    print("stop 异常:", repr(exc))
        cam_pool.shutdown(wait=False)
        for cap_obj in caps.values():
            cap_obj.release()


if __name__ == "__main__":
    main()