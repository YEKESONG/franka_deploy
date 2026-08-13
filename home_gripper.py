#!/usr/bin/env python3
"""最小夹爪 homing 工具：只连夹爪、只做 homing(归位校准/解卡)，不连机械臂、不动臂。

homing 会驱动两指到机械限位重新校准零位/满程——能解开顶在硬限位的卡死、并重置满程认知。
!! 安全：homing 过程会把指张到满程再全合。若夹爪正夹着东西(is_grasped=True)，homing 会把它
   压坏；默认检测到就跳过并提示，确认无物体后用 --force-when-grasped 强制。
默认 dry-run(只读状态不动)，加 --execute 才真正 homing。

用法举例：
  python home_gripper.py                         # dry-run，打印两只夹爪状态
  python home_gripper.py --execute --host 172.16.0.2   # 只 home 这一只(卡死那只)
  python home_gripper.py --execute --only left         # 按 left/right 标签 home
  python home_gripper.py --execute                      # home 两只
"""
import argparse
import os
import sys

from franky import Gripper


def read_state(tag, g):
    try:
        st = g.state
        print(f"[{tag}] width={st.width:.4f} max_width={st.max_width:.4f} is_grasped={st.is_grasped}")
        return bool(st.is_grasped)
    except Exception as e:
        print(f"[{tag}] 读状态失败，按未夹住处理: {type(e).__name__}: {e}")
        return False


def home_one(tag, host, args):
    print(f"\n=== {tag} @ {host} ===")
    try:
        g = Gripper(host)
    except Exception as e:
        print(f"[{tag}] 连接夹爪失败: {type(e).__name__}: {e}")
        return

    held = read_state(f"{tag} before", g)
    if held and not args.force_when_grasped:
        print(f"[{tag}] !! is_grasped=True：夹着东西，跳过 homing(会压坏)。"
              f"确认夹爪里无物体后加 --force-when-grasped 再跑")
        return
    if not args.execute:
        print(f"[{tag}] dry-run：加 --execute 才真正 homing")
        return

    try:
        print(f"[{tag}] homing...(指会先满张再全合，约几秒)")
        ok = g.homing()
        print(f"[{tag}] homing done: {ok}")
    except Exception as e:
        print(f"[{tag}] homing 异常: {type(e).__name__}: {e}")
        return

    # homing 结束时夹爪在物理满程；退到 rest_width 留余量，不长期顶在开侧限位
    if not args.skip_rest:
        try:
            ok = g.move_async(args.rest_width, args.gripper_speed).wait(args.timeout)
            print(f"[{tag}] rest->{args.rest_width:.3f} done: {ok}")
        except Exception as e:
            print(f"[{tag}] rest move 异常: {type(e).__name__}: {e}")

    read_state(f"{tag} after", g)


def main():
    p = argparse.ArgumentParser(description="只对夹爪做 homing(归位校准/解卡)，不动机械臂")
    p.add_argument("--host", default=None,
                   help="直接按 IP home 单只夹爪(忽略 --only)，最稳——卡死那只填它的 IP 即可")
    p.add_argument("--left-gripper-host", default="172.16.0.2")
    p.add_argument("--right-gripper-host", default="172.16.0.3")
    p.add_argument("--only", choices=("left", "right", "both"), default="both",
                   help="未指定 --host 时，按 left/right 标签选 home 哪只(默认 both)")
    p.add_argument("--gripper-speed", type=float, default=0.05, help="homing 后退到 rest 宽度的速度 m/s")
    p.add_argument("--rest-width", type=float, default=0.078,
                   help="homing 后退到的宽度，略低于物理上限不顶死")
    p.add_argument("--skip-rest", action="store_true", help="homing 后不退、留在物理满程")
    p.add_argument("--timeout", type=float, default=10.0, help="rest move 的 wait 超时(s)")
    p.add_argument("--force-when-grasped", action="store_true",
                   help="即便 is_grasped=True 也强制 homing(务必先确认夹爪里无物体，否则会压坏)")
    p.add_argument("--execute", action="store_true", help="真正执行 homing(默认 dry-run 只读状态)")
    args = p.parse_args()

    if args.host:
        targets = [(args.host, args.host)]
    else:
        targets = []
        if args.only in ("left", "both"):
            targets.append(("left", args.left_gripper_host))
        if args.only in ("right", "both"):
            targets.append(("right", args.right_gripper_host))

    for tag, host in targets:
        home_one(tag, host, args)


if __name__ == "__main__":
    main()
    # franky/libfranka 后台控制线程是非守护线程，正常 return 会卡住不退；一次性任务做完强制退出。
    sys.stdout.flush()
    os._exit(0)
