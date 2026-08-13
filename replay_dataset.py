#!/usr/bin/env python3
"""回放 LeRobot 数据集里某条 episode 的 action 序列到真实 FR3 双臂。

与 remote_acot_1.py 的区别：不连模型、不连相机，action 不来自 client.infer()，
而是从数据集读出，按 chunk-size(默认30) 顺序逐帧执行，用来观察机械臂实际运行情况。

数据集 action 16 维布局（与 state / 模型输出一致）：
  [0:7]  左臂关节(绝对弧度)  [7]  左夹爪(0=张开,1=闭合)
  [8:15] 右臂关节(绝对弧度)  [15] 右夹爪(0=张开,1=闭合)

运动方式：逐帧 JointMotion(asynchronous=True)，与部署管线一致，可直接对比。
夹爪：只在目标跳变时下发(move_async 会阻塞~1s，不能每帧调)。
"""
import argparse
import time

import numpy as np
from franky import Gripper
from franky import JointMotion
from franky import ReferenceType
from franky import Robot


JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def load_actions(args):
    """返回 (N,16) float64 的 action 序列。优先 .npy(numpy)，否则尝试读 parquet。"""
    path = args.actions
    if path.endswith(".npy"):
        return np.load(path).astype(np.float64)
    # parquet 直读（需要 pyarrow/pandas，franka 环境通常没有，建议先导出 .npy）
    try:
        import pandas as pd
    except ImportError as e:
        raise RuntimeError(
            "读 .parquet 需要 pandas/pyarrow，franka 环境没有；"
            "请先在 lerobot_tran 环境用 _export_ep0.py 导出 .npy 再用 --actions"
        ) from e
    df = pd.read_parquet(path)
    return np.stack(df["action"].to_numpy()).astype(np.float64)


def qpos(left, right, left_gripper, right_gripper):
    return np.r_[
        np.asarray(left.current_joint_state.position),
        left_gripper.width,
        np.asarray(right.current_joint_state.position),
        right_gripper.width,
    ].astype(np.float64)


def safe_target(action, q, mode, max_step, max_gripper_step):
    """对关节做绝对/增量 + 限位 + 单步限幅；夹爪部分本脚本不使用其输出。"""
    target = q + action if mode == "delta" else action
    lower = np.r_[JOINT_LOWER, 0.0, JOINT_LOWER, 0.0]
    upper = np.r_[JOINT_UPPER, 1.0, JOINT_UPPER, 1.0]
    target = np.clip(target, lower, upper)
    step_limit = np.r_[np.full(7, max_step), max_gripper_step, np.full(7, max_step), max_gripper_step]
    step = np.clip(target - q, -step_limit, step_limit)
    return np.clip(q + step, lower, upper)


def move_arms(left, right, target):
    left.move(JointMotion(target[:7].tolist(), ReferenceType.Absolute), asynchronous=True)
    right.move(JointMotion(target[8:15].tolist(), ReferenceType.Absolute), asynchronous=True)


def busy_wait(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def goto_start(left, right, left_gripper, right_gripper, a0, args):
    """阻塞移动到起始位姿 action[0]，并把夹爪置到起始值。"""
    print("移动到起始位姿 action[0] ...")
    left.relative_dynamics_factor = args.start_dynamics
    right.relative_dynamics_factor = args.start_dynamics
    left.move(JointMotion(a0[:7].tolist(), ReferenceType.Absolute), asynchronous=True)
    right.move(JointMotion(a0[8:15].tolist(), ReferenceType.Absolute), asynchronous=True)
    left.join_motion()
    right.join_motion()
    lg = (1.0 - round(float(a0[7]))) * args.gripper_max_width
    rg = (1.0 - round(float(a0[15]))) * args.gripper_max_width
    left_gripper.move(lg, args.gripper_speed)
    right_gripper.move(rg, args.gripper_speed)
    left.relative_dynamics_factor = args.dynamics
    right.relative_dynamics_factor = args.dynamics
    print("已到起始位姿。")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actions", default="episode0_actions.npy",
                   help=".npy 动作序列(默认 episode0)，或 .parquet(需 pandas)")
    p.add_argument("--left-host", default="172.16.0.3")
    p.add_argument("--right-host", default="172.16.0.2")
    p.add_argument("--left-gripper-host", default="172.16.0.3")
    p.add_argument("--right-gripper-host", default="172.16.0.2")
    p.add_argument("--hz", type=float, default=30.0, help="回放频率(数据集为30fps)")
    p.add_argument("--chunk-size", type=int, default=30, help="每次读取并顺序执行的 action 数")
    p.add_argument("--exec-every", type=int, default=1,
                   help="每 N 帧执行一个目标(降采样)，目标间隔=N/hz；限幅自动放大 N 倍")
    p.add_argument("--max-frames", type=int, default=0, help=">0 时只回放前 N 帧(调试)")
    p.add_argument("--action-mode", choices=["absolute", "delta"], default="absolute")
    p.add_argument("--max-step", type=float, default=0.06, help="关节单步限幅(rad)")
    p.add_argument("--max-gripper-step", type=float, default=0.2)
    p.add_argument("--gripper-max-width", type=float, default=0.08)
    p.add_argument("--gripper-speed", type=float, default=0.05)
    p.add_argument("--dynamics", type=float, default=0.2, help="回放时 relative_dynamics_factor")
    p.add_argument("--start-dynamics", type=float, default=0.1, help="去起始位姿时的较慢 dynamics")
    p.add_argument("--check", action="store_true", help="只加载并打印分块计划，不连机器人")
    p.add_argument("--verbose", action="store_true", help="逐帧打印 target(注意会增加循环开销)")
    p.add_argument("--execute", action="store_true", help="真机执行(默认空跑只打印)")
    args = p.parse_args()

    actions = load_actions(args)
    if args.max_frames > 0:
        actions = actions[: args.max_frames]
    n = len(actions)
    n_chunks = (n + args.chunk_size - 1) // args.chunk_size
    print(f"加载动作: {actions.shape}  共 {n} 帧 -> {n_chunks} 个 chunk(每块{args.chunk_size}) @ {args.hz}Hz")
    print(f"action[0]  = {np.round(actions[0], 3)}")
    print(f"action[-1] = {np.round(actions[-1], 3)}")
    _step = max(1, args.exec_every)
    print(f"每 {_step} 帧执行一个目标 -> {len(range(0, n, _step))} 个执行点, "
          f"间隔 {_step / args.hz:.3f}s, 关节限幅放大至 {args.max_step * _step:.3f} rad")

    if args.check:
        print("[--check] 仅校验动作与分块，未连接机器人。")
        return

    if not args.execute:
        print("[空跑] 未加 --execute：只打印 target，不下发真机。加 --execute 才真机执行。")

    left = Robot(args.left_host)
    right = Robot(args.right_host)
    left_gripper = Gripper(args.left_gripper_host or args.left_host)
    right_gripper = Gripper(args.right_gripper_host or args.right_host)
    left.recover_from_errors()
    right.recover_from_errors()
    left.relative_dynamics_factor = args.dynamics
    right.relative_dynamics_factor = args.dynamics

    dt = 1.0 / args.hz
    step = max(1, args.exec_every)
    period = step * dt                       # 相邻执行目标之间的真实时间间隔
    eff_max_step = args.max_step * step      # 限幅按降采样倍数放大，保持同样角速度上限
    eff_max_grip = args.max_gripper_step * step
    indices = list(range(0, n, step))
    last_lg = None
    last_rg = None
    print(f"每 {step} 帧执行一个目标 -> {len(indices)} 个执行点, 间隔 {period:.3f}s, "
          f"关节单步限幅放大至 {eff_max_step:.3f} rad")

    try:
        if args.execute:
            goto_start(left, right, left_gripper, right_gripper, actions[0], args)

        last_chunk = -1
        for fi in indices:
            t0 = time.perf_counter()
            a = actions[fi]

            cur_chunk = fi // args.chunk_size
            if cur_chunk != last_chunk:
                print(f"--- chunk {cur_chunk}/{n_chunks - 1}  帧 {fi} ---")
                last_chunk = cur_chunk

            q = qpos(left, right, left_gripper, right_gripper)
            q[7] = 1.0 - q[7] / args.gripper_max_width
            q[15] = 1.0 - q[15] / args.gripper_max_width
            q[[7, 15]] = np.clip(q[[7, 15]], 0.0, 1.0)

            target = safe_target(a, q, args.action_mode, eff_max_step, eff_max_grip)

            if args.execute:
                try:
                    move_arms(left, right, target)  # move() 也会重抛上一次的异步异常
                except Exception as e:
                    print("move 失败/异步异常:", repr(e))
                    return
                # 夹爪：只在 0/1 目标跳变时下发(move_async 阻塞~1s)
                lg = round(float(a[7]))
                rg = round(float(a[15]))
                if lg != last_lg:
                    left_gripper.move_async((1.0 - lg) * args.gripper_max_width, args.gripper_speed)
                    last_lg = lg
                if rg != last_rg:
                    right_gripper.move_async((1.0 - rg) * args.gripper_max_width, args.gripper_speed)
                    last_rg = rg

            if args.verbose:
                print(f"  帧{fi} target {np.round(target, 3)}")

            busy_wait(max(period - (time.perf_counter() - t0), 0.0))

        # 末尾：等最后一条 motion 完成并重抛延迟异步异常，再恢复
        if args.execute:
            try:
                left.join_motion()
                right.join_motion()
            except Exception as e:
                print("末尾异步异常:", repr(e))
            left.recover_from_errors()
            right.recover_from_errors()

    finally:
        if args.execute:
            left.stop()
            right.stop()
            left_gripper.stop()
            right_gripper.stop()
    print("回放结束。")


if __name__ == "__main__":
    main()
