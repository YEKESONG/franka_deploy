#!/usr/bin/env python3
"""Franka 右臂初始化脚本。

仅连接和控制右臂及其夹爪；初始化位姿与双臂版 init.py 的右臂完全一致。
默认为 dry-run，只有显式传入 --execute 才会产生动作。
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from franky import Gripper
from franky import JointMotion
from franky import ReferenceType
from franky import RealtimeConfig
from franky import Robot


# 与双臂版 init.py 中 RIGHT_INIT_Q 保持一致。
RIGHT_INIT_Q = [
    -0.10175985842943192,
    0.2569006085395813,
    0.2939009666442871,
    -1.7818063497543335,
    -0.003784595290198922,
    2.1116981506347656,
    1.1061593294143677,
]

RIGHT_INIT_GRIPPER_WIDTH = 0.08002275160551071


def main():
    parser = argparse.ArgumentParser(description="仅初始化 Franka 右臂及右夹爪")
    parser.add_argument("--right-host", default="172.16.0.3")
    parser.add_argument("--right-gripper-host", default=None)
    parser.add_argument(
        "--dynamics",
        type=float,
        default=0.15,
        help="手臂归位的 relative_dynamics_factor(0~1)。init 位姿已知安全，可适当提速",
    )
    parser.add_argument(
        "--gripper-speed",
        type=float,
        default=0.1,
        help="夹爪 move 速度 m/s，Franka Hand 上限≈0.1(homing 速度内部固定，不受此影响)",
    )
    parser.add_argument(
        "--gripper-open-width",
        type=float,
        default=0.078,
        help="'张开'目标宽度，略低于物理上限(~0.08)避免命令到硬限位收不敛→电机顶死卡住",
    )
    parser.add_argument(
        "--gripper-close-width",
        type=float,
        default=0.01,
        help="自检'先关'的目标宽度(留一点不全合到 0，避免空夹到底或夹到手指)",
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--skip-gripper", action="store_true")
    parser.add_argument(
        "--homing",
        action="store_true",
        help="对'空'夹爪做 homing(归位校准，~3s)：驱离限位+重置满程认知，解卡/防漂移。"
        "默认不做(只走更快的先关后开自检)；夹爪卡死或满程漂了再加 --homing",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    print("right init q:", [round(x, 4) for x in RIGHT_INIT_Q])
    print("right init gripper:", round(RIGHT_INIT_GRIPPER_WIDTH, 4))

    if not args.execute:
        print("dry run only; add --execute to move")
        return

    # 本机 PREEMPT_RT 内核未暴露 /sys/kernel/realtime，libfranka 会误判为非实时内核。
    # 始终忽略该检测，使系统 Python 和 Conda Python 下的启动行为一致。
    right = Robot(args.right_host, realtime_config=RealtimeConfig.Ignore)
    right_gripper = None
    if not args.skip_gripper:
        right_gripper = Gripper(args.right_gripper_host or args.right_host)

    right.recover_from_errors()
    right.relative_dynamics_factor = args.dynamics

    # 夹爪在 worker 线程中运行，与右臂归位并行；两者为独立连接，互不阻塞。
    # 先读 is_grasped：已夹住→只松开；空夹爪→默认先关后开自检；
    # 空夹爪且 --homing→全行程校准后退到 open_width。
    def gripper_routine(g):
        try:
            st = g.state
            held, width = bool(st.is_grasped), st.width
        except Exception as exc:
            held, width = False, None
            print(f"right gripper 读状态失败，按'未夹住'处理: {type(exc).__name__}: {exc}")
        print(
            "right gripper: "
            f"is_grasped={held} width={'?' if width is None else round(width, 4)}"
        )
        try:
            if held:
                print("right gripper 已夹住物体 → 直接张开(不 homing/不合)；清空后重跑可做完整 homing")
                g.move_async(args.gripper_open_width, args.gripper_speed).wait(args.timeout)
            elif args.homing:
                print("right gripper homing...(兼自检/校准)")
                g.homing()
                g.move_async(args.gripper_open_width, args.gripper_speed).wait(args.timeout)
                print("right gripper homing+退位 done")
            else:
                print("right gripper 空 → 先关后开自检(默认快速；要校准/解卡加 --homing)")
                g.move_async(args.gripper_close_width, args.gripper_speed).wait(args.timeout)
                g.move_async(args.gripper_open_width, args.gripper_speed).wait(args.timeout)
        except Exception as exc:
            print(f"right gripper 动作异常: {type(exc).__name__}: {exc}")

    pool = None
    gripper_futures = []
    if not args.skip_gripper:
        pool = ThreadPoolExecutor(max_workers=1)
        gripper_futures = [pool.submit(gripper_routine, right_gripper)]

    try:
        # return_when_finished 默认为 True；速度由 relative_dynamics_factor 控制。
        right.move(JointMotion(RIGHT_INIT_Q, ReferenceType.Absolute), asynchronous=True)
        right_done = right.join_motion(args.timeout)
        print("right motion done:", right_done)
        if not right_done:
            print("motion timeout")
    finally:
        right.stop()

    # 等待夹爪并行任务收尾（只影响夹爪，不阻塞已完成的手臂）。
    for future in gripper_futures:
        future.result()
    if pool is not None:
        pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
    # franky/libfranka 的后台控制线程是非守护线程，正常 return 后解释器会等它而卡住不退。
    # 复位是一次性任务，工作做完直接强制退出，保证脚本自己结束。
    sys.stdout.flush()
    os._exit(0)
