#!/usr/bin/env python3
"""单臂在线 VLA 部署：仅控制 172.16.0.3 及其夹爪。

本脚本沿用 remote_acot_1.py 的 IP/相机序列号映射与安全/平滑控制逻辑：
  - 机械臂和夹爪：172.16.0.3（模型 left 通道）
  - 图像：top=349522071247 + right=260322279398
  - state/action：8 维 [J0..J6, grip]

不连接 172.16.0.2；只发送与采集数据一致的 top + right 两路图像。
"""

import argparse
import os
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
from remote_acot_1 import busy_wait
from remote_acot_1 import diag_waypoints
from remote_acot_1 import fatal_reflex
from remote_acot_1 import img
from remote_acot_1 import load_init_state
from remote_acot_1 import nearest_start_idx
from remote_acot_1 import open_cam
from remote_acot_1 import vel_cap


ARM_HOST = "172.16.0.3"
MODEL_ARM_SLICE = slice(0, 7)
MODEL_GRIPPER_INDEX = 7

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
        description="仅控制 172.16.0.3（模型 left/action[0:8]）的单臂 VLA 真机部署"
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
    parser.add_argument("--actions-per-query", type=int, default=30)
    parser.add_argument("--exec-every", type=int, default=1)
    parser.add_argument("--replan-every", type=int, default=30)
    parser.add_argument("--gripper-max-width", type=float, default=0.08)
    parser.add_argument("--gripper-open-width", type=float, default=0.078)
    parser.add_argument("--gripper-min-width", type=float, default=0.005)
    parser.add_argument("--gripper-speed", type=float, default=0.1)
    parser.add_argument("--grasp-force", type=float, default=0.3)
    parser.add_argument("--grasp-thresh", type=float, default=0.3)
    parser.add_argument("--hold-on-grasp", action="store_true")
    parser.add_argument("--dynamics", type=float, default=0.2)
    parser.add_argument("--vel-margin", type=float, default=0.4)
    parser.add_argument("--execute", action="store_true", help="真机执行（默认只推理，不下发动作）")
    parser.add_argument("--blocking", action="store_true")
    parser.add_argument("--align-start", action="store_true")
    parser.add_argument("--align-window", type=int, default=8)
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
    return args


def main():
    args = parse_args()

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
    cap = vel_cap(robot, args.dynamics, args.vel_margin)
    last_grip = None if init_state is None else int(round(float(np.clip(init_state[7], 0.0, 1.0))))
    gripper_width_cache = None
    gripper_width_dirty = True

    n_wp = len(range(0, args.actions_per_query, step_n))
    horizon_s = max(0, n_wp - 1) * period
    replan_s = max(1, args.replan_every) * dt
    aligned = "[对齐]" if horizon_s >= replan_s - period - 1e-9 else "[!! horizon<replan：会走停顿挫]"
    print(
        f"路点间隔 period={period:.3f}s | 执行horizon={n_wp}点≈{horizon_s:.2f}s "
        f"vs 重规划周期≈{replan_s:.2f}s {aligned}"
    )
    print(f"via 速度上限 ACTIVE L={np.round(cap, 2)} rad/s")

    def read_state():
        nonlocal gripper_width_cache, gripper_width_dirty
        if gripper_width_dirty or gripper_width_cache is None:
            gripper_width_cache = gripper.width
            gripper_width_dirty = False
        return single_arm_qpos(robot, gripper_width_cache, args.gripper_max_width)

    def infer_chunk():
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
        output = client.infer(obs)
        infer_done = time.perf_counter()
        chunk = np.asarray(output["actions"], dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] < 8:
            raise RuntimeError(f"模型 actions 应为 (N,>=8)，实际 {chunk.shape}")
        chunk = chunk[:, :8]
        if not np.isfinite(chunk).all():
            raise SafetyStop("模型 active action[0:8] 含 NaN/Inf")
        if args.dump_obs:
            dump_obs(obs, chunk)
        print(
            f"new chunk {chunk.shape} | obs时臂速 L={vmax:.3f} rad/s "
            f"| 取像={1e3 * (camera_done - start):.0f}ms "
            f"infer_wall={1e3 * (infer_done - camera_done):.0f}ms "
            f"| server={output.get('server_timing')}"
        )
        return chunk

    def send_chunk(chunk):
        nonlocal last_grip, gripper_width_dirty
        indices = list(range(step_n - 1, min(args.actions_per_query, len(chunk)), step_n))
        if not indices:
            raise SafetyStop("模型 chunk 太短，无可执行路点")
        points = chunk[indices]
        gripper_futures = []
        if args.execute:
            segment = points[:, MODEL_ARM_SLICE]
            diag_waypoints("L/172.16.0.3", segment, period, cap, robot.current_joint_state.position)
            if args.align_start:
                index0 = nearest_start_idx(segment, robot.current_joint_state.position, args.align_window)
                if index0 > 0 and len(segment) - index0 >= 2:
                    print(f"[L] align: 跳过前 {index0} 点，从最近 action 起步")
                    segment = segment[index0:]
            try:
                robot.move(
                    JointWaypointMotion(build_waypoints(segment, period, cap)),
                    asynchronous=True,
                )
            except Exception as exc:
                hit = fatal_reflex(robot)
                if hit:
                    raise SafetyStop(f"[L] 下发时检测到真实 reflex/碰撞: {hit}") from exc
                print(f"[L] override 失败（可恢复 glitch），跳过本次: {type(exc).__name__}: {exc}")

            grip = 1 if float(points[-1, MODEL_GRIPPER_INDEX]) >= args.grasp_thresh else 0
            if grip != last_grip:
                try:
                    if grip == 1:
                        future = gripper.grasp_async(
                            0.0,
                            args.gripper_speed,
                            args.grasp_force,
                            0.005,
                            args.gripper_max_width,
                        )
                        action_name = "抓取"
                    else:
                        future = gripper.move_async(args.gripper_open_width, args.gripper_speed)
                        action_name = "张开"
                    gripper_futures.append(("L", action_name, future))
                    gripper_width_dirty = True
                    last_grip = grip
                except Exception as exc:
                    print(f"[L] 夹爪下发失败，保持旧目标下轮重试: {type(exc).__name__}: {exc}")
        return len(points), gripper_futures

    try:
        replan_period = max(1, args.replan_every) * dt
        mode = "blocking 同步阻塞" if args.blocking else f"async 异步 replan_period={replan_period:.3f}s"
        print(f"执行模式: {mode}")
        step = 0
        consecutive_recover = 0
        while args.steps <= 0 or step < args.steps:
            cycle_start = time.perf_counter()
            if args.execute and robot.has_errors:
                hit = fatal_reflex(robot)
                if hit:
                    raise SafetyStop(f"[L] 真实 reflex/碰撞/急停: {hit}")
                consecutive_recover += 1
                if consecutive_recover > args.max_recover:
                    raise SafetyStop(
                        f"连续 {consecutive_recover} 轮可恢复错误(>{args.max_recover})，疑似持续异常"
                    )
                print(
                    f"[L] 可恢复错误 recover({consecutive_recover}/{args.max_recover}): "
                    f"{robot.state.current_errors}"
                )
                robot.recover_from_errors()
            else:
                consecutive_recover = 0

            chunk = infer_chunk()
            _, gripper_futures = send_chunk(chunk)
            if args.blocking and args.execute:
                try:
                    if not robot.join_motion(args.timeout):
                        print(f"[L] join 超时({args.timeout}s)，继续")
                except Exception as exc:
                    hit = fatal_reflex(robot)
                    if hit:
                        raise SafetyStop(f"[L] join 时检测到真实 reflex/碰撞: {hit}") from exc
                    print(f"[L] join 异常（可恢复），跳过: {type(exc).__name__}: {exc}")
            else:
                used = time.perf_counter() - cycle_start
                busy_wait(max(replan_period - used, 0.0))

            if args.hold_on_grasp and args.execute and gripper_futures:
                for name, action_name, future in gripper_futures:
                    try:
                        ok = future.wait(args.timeout)
                        print(f"[{name}] hold 等夹爪{action_name} done={ok}")
                    except Exception as exc:
                        print(f"[{name}] 夹爪 wait 异常: {type(exc).__name__}: {exc}")
            print(
                f"step {step} cycle={time.perf_counter() - cycle_start:.3f}s "
                f"{'[blocking]' if args.blocking else '[async]'}"
            )
            step += 1

    except SafetyStop as exc:
        print(f"\n!! 安全停机（真实碰撞/超力/超限/急停、持续异常或非法 action）: {exc}")
    finally:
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
