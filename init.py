#!/usr/bin/env python3
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from franky import Gripper
from franky import JointMotion
from franky import ReferenceType
from franky import Robot


LEFT_INIT_Q = [
    -0.2010764479637146,
    0.3159450888633728,
    -0.03324521705508232,
    -1.5299077033996582,
    0.026549851521849632,
    1.8504071235656738,
    0.6707918643951416,
]

RIGHT_INIT_Q = [
    -0.10175985842943192,
    0.2569006085395813,
    0.2939009666442871,
    -1.7818063497543335,
    -0.003784595290198922,
    2.1116981506347656,
    1.1061593294143677,
]

LEFT_INIT_GRIPPER_WIDTH = 0.07999999076128006
RIGHT_INIT_GRIPPER_WIDTH = 0.08002275160551071


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left-host", default="172.16.0.2")
    parser.add_argument("--right-host", default="172.16.0.3")
    parser.add_argument("--left-gripper-host", default=None)
    parser.add_argument("--right-gripper-host", default=None)
    parser.add_argument("--dynamics", type=float, default=0.15,
                        help="手臂归位的 relative_dynamics_factor(0~1)。init 位姿已知安全，可适当提速")
    parser.add_argument("--gripper-speed", type=float, default=0.1,
                        help="夹爪 move 速度 m/s，Franka Hand 上限≈0.1(homing 速度内部固定，不受此影响)")
    parser.add_argument("--gripper-open-width", type=float, default=0.078,
                        help="'张开'目标宽度，略低于物理上限(~0.08)避免命令到硬限位收不敛→电机顶死卡住")
    parser.add_argument("--gripper-close-width", type=float, default=0.01,
                        help="自检'先关'的目标宽度(留一点不全合到 0，避免空夹到底或夹到手指)")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--skip-gripper", action="store_true")
    parser.add_argument("--homing", action="store_true",
                        help="对'空'夹爪做 homing(归位校准，~3s/只)：驱离限位+重置满程认知，解卡/防漂移。"
                             "默认不做(只走更快的先关后开自检)；夹爪卡死或满程漂了再加 --homing")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    print("left init q:", [round(x, 4) for x in LEFT_INIT_Q])
    print("right init q:", [round(x, 4) for x in RIGHT_INIT_Q])
    print("left init gripper:", round(LEFT_INIT_GRIPPER_WIDTH, 4))
    print("right init gripper:", round(RIGHT_INIT_GRIPPER_WIDTH, 4))

    if not args.execute:
        print("dry run only; add --execute to move")
        return

    left = Robot(args.left_host)
    right = Robot(args.right_host)
    left_gripper = Gripper(args.left_gripper_host or args.left_host)
    right_gripper = Gripper(args.right_gripper_host or args.right_host)

    left.recover_from_errors()
    right.recover_from_errors()
    left.relative_dynamics_factor = args.dynamics
    right.relative_dynamics_factor = args.dynamics

    # 夹爪处理(每只一条 worker 线程并行跑)，与手臂归位同时进行——两者是独立连接，互不阻塞。
    # 先读 is_grasped 决定：已夹住→只松开(绝不 homing/合，会压坏)；空(默认)→先关后开自检(快)；
    # 空且 --homing→homing(全行程开合=自检+校准+解卡，~3s，结束退到 open_width)。
    # 注：Franka Hand 经 franky 无连续力读数，只有 is_grasped(布尔)+width，"受力"只能判有/无。
    def gripper_routine(nm, g):
        try:
            st = g.state
            held, w = bool(st.is_grasped), st.width
        except Exception as e:
            held, w = False, None
            print(f"{nm} gripper 读状态失败，按'未夹住'处理: {type(e).__name__}: {e}")
        print(f"{nm} gripper: is_grasped={held} width={'?' if w is None else round(w, 4)}")
        try:
            if held:
                print(f"{nm} gripper 已夹住物体 → 直接张开(不 homing/不合)；清空后重跑可做完整 homing")
                g.move_async(args.gripper_open_width, args.gripper_speed).wait(args.timeout)
            elif args.homing:
                # --homing：全行程开→合(找限位)兼自检+校准+解卡；结束在物理满程→退到 open_width。慢(~3s)
                print(f"{nm} gripper homing...(兼自检/校准)")
                g.homing()
                g.move_async(args.gripper_open_width, args.gripper_speed).wait(args.timeout)
                print(f"{nm} gripper homing+退位 done")
            else:
                # 默认(快)：先关后开自检，确认两向行程正常，不做 ~3s 的 homing
                print(f"{nm} gripper 空 → 先关后开自检(默认快速；要校准/解卡加 --homing)")
                g.move_async(args.gripper_close_width, args.gripper_speed).wait(args.timeout)
                g.move_async(args.gripper_open_width, args.gripper_speed).wait(args.timeout)
        except Exception as e:
            print(f"{nm} gripper 动作异常: {type(e).__name__}: {e}")

    pool = ThreadPoolExecutor(max_workers=2)
    gfuts = []
    if not args.skip_gripper:
        gfuts = [pool.submit(gripper_routine, nm, g)
                 for nm, g in (("left", left_gripper), ("right", right_gripper))]

    try:
        # 手臂归位：两臂 async move 已并行；此处又与夹爪 worker 线程并行 → 整体 ≈ max(臂, 夹爪) 而非相加。
        # return_when_finished 默认 True：到位即结束，控制线程随之退出。速度由 relative_dynamics_factor 控制。
        left.move(JointMotion(LEFT_INIT_Q, ReferenceType.Absolute), asynchronous=True)
        right.move(JointMotion(RIGHT_INIT_Q, ReferenceType.Absolute), asynchronous=True)
        left_done = left.join_motion(args.timeout)
        right_done = right.join_motion(args.timeout)
        print("left motion done:", left_done)
        print("right motion done:", right_done)
        if not left_done or not right_done:
            print("motion timeout")
    finally:
        left.stop()
        right.stop()

    # 等夹爪并行任务收尾(只影响夹爪，不阻塞已完成的手臂)
    for f in gfuts:
        f.result()
    pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
    # franky/libfranka 的后台控制线程是非守护线程，正常 return 后解释器会等它而卡住不退。
    # 复位是一次性任务，工作做完直接强制退出，保证脚本自己结束。
    sys.stdout.flush()
    os._exit(0)
