#!/usr/bin/env python3
"""在线 VLA 部署：obs=真实双臂关节+三路 RealSense 图像，action=远程 client.infer()。

执行模型(平滑版 B = ①+②)：
  ② 每个推理 chunk 的降采样点打包成一条 JointWaypointMotion，带 via 速度(整向量
     缩放到 ≤ dynamics×关节速度上限)，点间不刹车 → chunk 内全程平滑(消除走停顿挫)。
  ① 去掉 chunk 边界的强制 join 停车，改预取：下发当前段(async) → 运动期间 infer
     下一段(延迟被运动覆盖) → join 等当前段自然完成 → 立即下发下一段 → 边界无停顿。
夹爪只在 0/1 跳变时 move_async(阻塞~1s，不能每帧调)。
16 维 action: [左7关节, 左夹爪, 右7关节, 右夹爪]，夹爪 0=张开/1=闭合。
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
from franky import JointWaypoint
from franky import JointWaypointMotion
from franky import ReferenceType
from franky import Robot
from franky import RobotMode
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy


JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
# FR3 关节速度上限(rad/s)，仅作 robot.joint_velocity_limit 读取失败时的兜底
FR3_JVEL = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
# 安全 home(零点)，源自 init.py 的常量，按 host 映射。
# !! init.py 的 left/right 与本脚本对调(IP 相反)：init.py LEFT_INIT_Q 发给 172.16.0.2(本脚本 right)，
# RIGHT_INIT_Q 发给 172.16.0.3(本脚本 left)。这里按 host 取，绝不按 'left/right' 名字套，否则发错臂 → 撞。
HOME_Q_BY_HOST = {
    # init.py LEFT_INIT_Q (host 172.16.0.2)
    "172.16.0.2": [-0.2010764479637146, 0.3159450888633728, -0.03324521705508232,
                   -1.5299077033996582, 0.026549851521849632, 1.8504071235656738, 0.6707918643951416],
    # init.py RIGHT_INIT_Q (host 172.16.0.3)
    "172.16.0.3": [-0.10175985842943192, 0.2569006085395813, 0.2939009666442871,
                   -1.7818063497543335, -0.003784595290198922, 2.1116981506347656, 1.1061593294143677],
}

# 真实 reflex/碰撞/超力/超限/急停 —— 命中任一即立刻安全停机，绝不 recover 重跑。
# 刻意不含 *_motion_generator_*_discontinuity 这类：那是异步抢占(updateMotion)从当前
# pos/vel 重锚轨迹时的瞬时输入不连续(Ruckig glitch)，可 recover 重试，不是物理碰撞。
REFLEX_FATAL_FIELDS = (
    "cartesian_reflex", "joint_reflex",
    "self_collision_avoidance_violation",
    "cartesian_position_limits_violation", "joint_position_limits_violation",
    "cartesian_velocity_violation", "joint_velocity_violation",
    "power_limit_violation", "tau_j_range_violation",
    "force_control_safety_violation", "instability_detected",
    "cartesian_velocity_profile_safety_violation",
)


class SafetyStop(Exception):
    """检测到真实碰撞/超力/超限/急停时抛出，让主循环跳出 → finally 里 stop() 安全停机。"""


def fatal_reflex(robot):
    """命中的致命错误(真碰撞/超力/超限/用户急停)字段名列表；返回空 = 只是可恢复的瞬时 glitch。"""
    try:
        st = robot.state
        errs = st.current_errors
        mode = st.robot_mode
    except Exception:
        return []
    hit = [f for f in REFLEX_FATAL_FIELDS if getattr(errs, f, False)]
    if mode == RobotMode.UserStopped:
        hit.append("UserStopped(用户急停)")
    return hit


class RealSenseColorCamera:
    def __init__(self, serial, width, height, fps, warmup=10):
        import pyrealsense2 as rs

        self.serial = serial
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self._pipeline.start(config)
        # 预热：丢弃启动初期的帧，等自动曝光/白平衡收敛(否则第一帧偏暗/偏色，污染首次推理)
        for _ in range(warmup):
            try:
                self._pipeline.wait_for_frames(1000)
            except RuntimeError:
                break

    def read(self):
        # 抽干内部队列里积压的旧帧，只保留最新一帧(防止读到 ~1.5s 前的陈旧画面)
        frame = None
        while True:
            f = self._pipeline.poll_for_frames()
            if not f:
                break
            frame = f
        if frame is None:
            # 队列暂时为空，阻塞等下一帧到来
            try:
                frame = self._pipeline.wait_for_frames(500)
            except RuntimeError as e:
                raise RuntimeError(f"RealSense {self.serial} frame timeout") from e
        color = frame.get_color_frame()
        if not color:
            return False, None
        return True, np.asanyarray(color.get_data())

    def release(self):
        self._pipeline.stop()


def open_cam(serial, width, height, fps):
    return RealSenseColorCamera(serial, width, height, fps)


def open_cameras(args):
    caps = {}
    # ACoT: top/left/right ; pi05: cam_high/cam_left_wrist/cam_right_wrist
    keys = (("cam_high", "cam_left_wrist", "cam_right_wrist")
            if args.service == "pi05" else ("top", "left", "right"))
    try:
        caps[keys[0]] = open_cam(args.top_cam, args.cam_width, args.cam_height, args.cam_fps)
        caps[keys[1]] = open_cam(args.left_cam, args.cam_width, args.cam_height, args.cam_fps)
        caps[keys[2]] = open_cam(args.right_cam, args.cam_width, args.cam_height, args.cam_fps)
        return caps
    except Exception:
        for cap in caps.values():
            cap.release()
        raise


def img(cap, chw=False):
    ok, frame = cap.read() # 480*640*3 #uint8
    if not ok:
        raise RuntimeError(f"RealSense {cap.serial} camera read failed")
    # return frame
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = image_tools.resize_with_pad(frame, 224, 224)
    frame = image_tools.convert_to_uint8(frame)  # ACoT: HWC 224x224x3
    if chw:
        frame = np.transpose(frame, (2, 0, 1))   # pi05: CHW 3x224x224
    return frame


def qpos(left, right, left_width, right_width):
    """组装 16 维 state。关节走 1kHz 实时(current_joint_state，~1-2ms 新鲜)；夹爪宽度由调用方
    传入——夹爪状态走慢速通道、读一次较贵，宽度缓存策略见 read_state(只在夹爪动过时才重读)。"""
    return np.r_[
        np.asarray(left.current_joint_state.position),
        left_width,
        np.asarray(right.current_joint_state.position),
        right_width,
    ].astype(np.float64)


def busy_wait(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def vel_cap(robot, dynamics, margin):
    """via 速度上限 = dynamics × 关节速度上限 × margin(留余量防 Ruckig -100)。"""
    try:
        vl = np.asarray(robot.joint_velocity_limit, dtype=float).reshape(-1)[:7]
        if vl.size != 7 or not np.all(vl > 0):
            raise ValueError("bad joint_velocity_limit")
    except Exception:
        vl = FR3_JVEL
    return dynamics * margin * vl


def build_waypoints(pts7, period, cap):
    """pts7:(k,7) 绝对关节路点 -> 带 via 速度的 JointWaypoint 列表。

    via 速度 = 相邻点差/period；整向量统一缩放到 ≤ cap(绝不逐关节 clip，否则方向
    被扭曲 → Ruckig 在每个 via 点过冲抖动)；末点速度置 0，平滑收尾到 chunk 边界。
    """
    pts7 = np.clip(np.asarray(pts7, dtype=np.float64), JOINT_LOWER, JOINT_UPPER)
    k = len(pts7)
    wps = []
    for i in range(k):
        if i < k - 1:
            v = (pts7[i + 1] - pts7[i]) / period
            ratio = float(np.max(np.abs(v) / cap))
            if ratio > 1.0:
                v = v / ratio
        else:
            v = np.zeros(7, dtype=np.float64)
        wps.append(JointWaypoint(JointState(pts7[i], v), ReferenceType.Absolute))
    return wps


def nearest_start_idx(pts7, q_now, window):
    """在 pts7 前 window 个绝对路点里，找与当前关节 q_now 欧氏距离最近的下标。

    补偿 infer/通信延迟：chunk 第0点≈推理时刻的(滞后)观测位置，等下发时臂已走过它；
    若仍从第0点(绝对路点)起步，Ruckig 会把臂从当前(更靠前)位置拽回第0点 → 起步回撤。
    改从"最贴近当前真实位置"的路点起步，相位对齐，消除这段回撤。只在前 window 个点里找，
    避免轨迹折返(如 J7 先探后收)时误匹配到后半段、把臂往回拽得更远。
    """
    p = np.asarray(pts7, dtype=np.float64)
    w = int(min(len(p), max(1, window)))
    d = np.linalg.norm(p[:w] - np.asarray(q_now, dtype=np.float64), axis=1)
    return int(d.argmin())


def diag_waypoints(name, pts7, period, cap, q_now):
    """下发前自检，定位 Ruckig -100(ErrorInvalidInput)的来源。只打印，不改逻辑。"""
    p = np.asarray(pts7, dtype=np.float64)
    msgs = [f"k={len(p)}"]
    if not np.isfinite(p).all():
        msgs.append(f"!! NaN/Inf @ {np.argwhere(~np.isfinite(p)).tolist()}")
    out_lo = (p < JOINT_LOWER - 1e-9).any(axis=0)
    out_hi = (p > JOINT_UPPER + 1e-9).any(axis=0)
    if out_lo.any() or out_hi.any():
        msgs.append(f"!! 越限 关节{np.where(out_lo | out_hi)[0].tolist()}")
    if len(p) >= 2:
        v = np.diff(p, axis=0) / period
        ratio = np.abs(v) / cap
        j = int(ratio.max(axis=0).argmax())
        # 净位移/路程：≈1=单向扫动(真运动)，≈0=来回抖(模型在该维噪声)
        net = abs(p[-1, j] - p[0, j])
        tv = float(np.abs(np.diff(p[:, j])).sum())
        # 绝对起→末：跨步一路朝一个方向爬(逼近±极限)=追不上的runaway；在某值附近=正常
        msgs.append(f"via/cap_max={ratio.max():.2f}(关节{j} {p[0,j]:+.2f}→{p[-1,j]:+.2f} net/tv={net/(tv+1e-9):.2f})")
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        nrep = int((seg < 1e-6).sum())
        if nrep:
            msgs.append(f"!! 重复点 {nrep} 段")
    if q_now is not None:
        msgs.append(f"首点-当前_max={np.abs(p[0] - np.asarray(q_now)).max():.3f}rad")
    print(f"[diag {name}] " + " | ".join(msgs))


def dump_obs(obs, actions=None, out_dir="obs_dump"):
    """把一帧 obs(三路图像 + 16维 state + prompt)及模型输出 actions 落盘，供离线核对。

    obs["images"][k] 是送进模型前的 RGB uint8 224x224；cv2.imwrite 需 BGR 故转一下。
    另存一张 combo(三路横向拼接)方便一眼看全。state/prompt/actions 摘要写进同名 .txt，
    完整 actions 另存 {tag}_actions.npy。actions 为 (N,16) 绝对动作，可为 None。
    """
    os.makedirs(out_dir, exist_ok=True)
    tag = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    rgbs = []
    for name, im in obs["images"].items():
        rgb = np.asarray(im)
        if rgb.ndim == 3 and rgb.shape[0] == 3:  # pi05 CHW -> HWC for imwrite/拼接
            rgb = np.transpose(rgb, (1, 2, 0))
        rgbs.append(rgb)
        cv2.imwrite(os.path.join(out_dir, f"{tag}_{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if rgbs:
        combo = cv2.cvtColor(np.concatenate(rgbs, axis=1), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out_dir, f"{tag}_combo.png"), combo)
    state = np.asarray(obs["state"], dtype=np.float64)
    lines = [
        f"prompt: {obs.get('prompt')}",
        f"images: {list(obs['images'].keys())}  shape={rgbs[0].shape if rgbs else None}",
        f"state[16] = {np.array2string(state, precision=4, separator=', ')}",
        f"左关节[0:7]  = {np.round(state[0:7], 4).tolist()}",
        f"左夹爪[7]    = {state[7]:.4f}",
        f"右关节[8:15] = {np.round(state[8:15], 4).tolist()}",
        f"右夹爪[15]   = {state[15]:.4f}",
    ]
    if actions is not None:
        a = np.asarray(actions, dtype=np.float64)
        np.save(os.path.join(out_dir, f"{tag}_actions.npy"), a)  # 全量 chunk 供离线分析
        lines += [
            "",
            f"--- actions {a.shape} (绝对动作) ---",
            f"first[0] : 左{np.round(a[0, 0:7], 4).tolist()} Lgrip={a[0, 7]:.3f} | 右{np.round(a[0, 8:15], 4).tolist()} Rgrip={a[0, 15]:.3f}",
            f"last[-1] : 左{np.round(a[-1, 0:7], 4).tolist()} Lgrip={a[-1, 7]:.3f} | 右{np.round(a[-1, 8:15], 4).tolist()} Rgrip={a[-1, 15]:.3f}",
            f"左夹爪时序[:,7]  = {np.round(a[:, 7], 3).tolist()}",
            f"右夹爪时序[:,15] = {np.round(a[:, 15], 3).tolist()}",
        ]
    with open(os.path.join(out_dir, f"{tag}_state.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # 追加一行到汇总文件，便于和 server 端逐帧对数据(全 16 维 state，高精度)
    summ = os.path.join(out_dir, "all_states.csv")
    new_file = not os.path.exists(summ)
    with open(summ, "a") as f:
        if new_file:
            f.write("tag,prompt," + ",".join(f"s{i}" for i in range(16)) + "\n")
        f.write(f'{tag},"{obs.get("prompt")}",' + ",".join(f"{v:.6f}" for v in state) + "\n")
    print(f"[dump] -> {out_dir}/{tag}_*  state={np.round(state, 3).tolist()}"
          + (f"  actions{np.asarray(actions).shape}" if actions is not None else ""))
    return tag


def load_init_state(parquet_path, n_frames=5):
    """从 lerobot parquet 读 observation.state 前 n 帧求均值作为初始 16 维位姿。

    state 布局同部署：[L0..L6, Lgrip, R0..R6, Rgrip]，夹爪 0=张开/1=闭合。
    录制开头机械臂静止、前几帧通常完全相同，取均值只是兜底抗噪。
    """
    import pyarrow.parquet as pq

    path = os.path.expanduser(parquet_path)
    rows = pq.read_table(path, columns=["observation.state"]).column("observation.state").to_pylist()
    if not rows:
        raise RuntimeError(f"{path} 无 observation.state 数据")
    arr = np.asarray(rows[: max(1, n_frames)], dtype=np.float64)  # (n,16)
    return arr.mean(axis=0)


def _move_both(left, right, lq, rq, dyn, timeout):
    """双臂并行同步到绝对关节目标。速度由 robot.relative_dynamics_factor 控制——
    不在 JointMotion 里再传 relative_dynamics_factor，否则会和 robot 的相乘 → 异常变慢(见 init.py)。"""
    lq = np.clip(np.asarray(lq, dtype=np.float64), JOINT_LOWER, JOINT_UPPER)
    rq = np.clip(np.asarray(rq, dtype=np.float64), JOINT_LOWER, JOINT_UPPER)
    left.relative_dynamics_factor = dyn
    right.relative_dynamics_factor = dyn
    left.move(JointMotion(JointState(lq), ReferenceType.Absolute), asynchronous=True)
    right.move(JointMotion(JointState(rq), ReferenceType.Absolute), asynchronous=True)
    ld = left.join_motion(timeout)
    rd = right.join_motion(timeout)
    if not (ld and rd):
        print(f"[init] !! 归位未在 {timeout}s 内完成 left_done={ld} right_done={rd}")


def goto_init(left, right, left_gripper, right_gripper, init16, args):
    """两段式归位(防撞)：① 先开夹爪 + 双臂回安全 home(零点) → ② 再到数据集起始位姿。

    home 按 host 取(见 HOME_Q_BY_HOST 注释，left/right 与 init.py 对调)。两段都用保守
    init_dynamics 慢速接近；第①段先把臂收到已知安全姿态，避免直奔数据集位姿时蹭到周围环境。
    夹爪：动臂前先读 is_grasped——启动时已夹住物体的那只末尾只保持张开、不按数据集宽度去合，
    避免夹更狠/重新抓取；空的才按数据集起始夹爪宽度设置。
    """
    lq_home = HOME_Q_BY_HOST.get(args.left_host)
    rq_home = HOME_Q_BY_HOST.get(args.right_host)
    # 动臂前先读 is_grasped：必须在 open 之前读(open 会清掉抓取标志)。启动时已夹着东西的那只，
    # 末尾只保持张开、不按数据集宽度(可能是闭合)去合，避免夹更狠/把刚松开的东西重新抓住。
    held = {}
    for nm, g in (("L", left_gripper), ("R", right_gripper)):
        try:
            held[nm] = bool(g.state.is_grasped)
        except Exception as e:
            held[nm] = False
            print(f"[init] {nm} 夹爪读 is_grasped 失败，按未夹住处理: {type(e).__name__}: {e}")
    print(f"[init] 夹爪 is_grasped L={held['L']} R={held['R']}")
    # 先把夹爪开到已知安全态(松开任何夹着的东西)再动臂(用 gripper_open_width 而非 open()/物理上限，避免顶死硬限位)
    left_gripper.move(args.gripper_open_width, args.gripper_speed)
    right_gripper.move(args.gripper_open_width, args.gripper_speed)
    # ① 回安全 home(零点)
    if lq_home is None or rq_home is None:
        print(f"[init] !! 未知 host 的 home(left={args.left_host} right={args.right_host})，"
              f"跳过回零点直奔数据集位姿——注意防撞")
    else:
        print("[init] ① 回安全 home(零点)")
        _move_both(left, right, lq_home, rq_home, args.init_dynamics, args.timeout)
    # ② 从 home 到数据集 episode 起始位姿
    print("[init] ② 去数据集起始位姿")
    _move_both(left, right, init16[0:7], init16[8:15], args.init_dynamics, args.timeout)
    lg = float(np.clip(init16[7], 0.0, 1.0))
    rg = float(np.clip(init16[15], 0.0, 1.0))
    # 夹爪目标宽度：按归一化基准换算并封顶到 gripper_open_width(全开也不顶死硬限位)。
    # 但启动时已夹住物体的那只只保持张开、跳过数据集宽度，避免夹更狠/重新抓取。
    for nm, g, grip in (("L", left_gripper, lg), ("R", right_gripper, rg)):
        if held[nm]:
            print(f"[init] {nm} 夹爪启动时已夹住物体 → 保持张开，跳过数据集宽度({grip:.2f})")
            continue
        # 按归一化基准换算宽度，两端都封：上限 open_width(不顶开侧硬限位)、下限 min_width(不顶闭合侧硬限位)
        width = float(np.clip((1.0 - grip) * args.gripper_max_width,
                              args.gripper_min_width, args.gripper_open_width))
        g.move(width, args.gripper_speed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-host0", default="policy-server.example.com")
    p.add_argument("--server-host1", default="172.16.0.1")
    p.add_argument("--server-port", type=int, default=8000)
    p.add_argument("--left-host", default="172.16.0.3")
    p.add_argument("--right-host", default="172.16.0.2")
    p.add_argument("--left-gripper-host", default="172.16.0.3")
    p.add_argument("--right-gripper-host", default="172.16.0.2")
    p.add_argument("--top-cam", default="349522071247")
    p.add_argument("--right-cam", default="260322279024")
    p.add_argument("--left-cam", default="260322279398")
    p.add_argument("--cam-width", type=int, default=640)
    p.add_argument("--cam-height", type=int, default=480)
    p.add_argument("--cam-fps", type=int, default=15)  # 10 不是 RealSense 合法档位；640x480 三台共同支持 15/30/60
    p.add_argument("--service", choices=["acot", "pi05"], default="acot",
                   help="部署服务：acot(图像HWC 224x224x3, key top/left/right) 或 "
                        "pi05(图像CHW 3x224x224, key cam_high/cam_left_wrist/cam_right_wrist)")
    p.add_argument("--prompt", default="clean the desktop")
    p.add_argument("--hz", type=float, default=35.0)
    p.add_argument("--steps", type=int, default=0, help="执行多少个 chunk(0=无限，Ctrl-C 停)")
    p.add_argument("--actions-per-query", type=int, default=30,
                   help="每个推理 chunk 取前多少帧用于规划路点")
    p.add_argument("--exec-every", type=int, default=1,
                   help="每 N 帧取一个路点；路点间隔=N/hz")
    p.add_argument("--replan-every", type=int, default=30,
                   help="每隔多少帧重规划一次(重规划周期=N/hz，须≥推理耗时，~0.12s≈4帧@30hz)")
    p.add_argument("--gripper-max-width", type=float, default=0.08,
                   help="夹爪物理满程：用作 state 归一化基准(read_state)与 grasp 的 epsilon_outer。"
                        "须与训练数据夹爪归一化口径一致(原始默认 0.08)——改它=改模型输入分布，慎调")
    p.add_argument("--gripper-open-width", type=float, default=0.078,
                   help="'张开'命令的目标宽度，略低于物理上限避免命令到硬限位收不敛→电机顶死卡住。"
                        "仅用于下发开命令(归位/运行)，不参与 state 归一化")
    p.add_argument("--gripper-min-width", type=float, default=0.005,
                   help="归位时 move 闭合命令的下限，略高于 0 避免命令到精确 0 顶死闭合侧硬限位"
                        "(同开端留余量；运行中闭合走 grasp 力控不受此限)")
    p.add_argument("--gripper-speed", type=float, default=0.1,
                   help="夹爪开合速度 m/s，Franka Hand 上限≈0.1；归位 open/move 与运行中 move_async 共用")
    p.add_argument("--grasp-force", type=float, default=0.3,
                   help="闭合用 grasp 力控(夹到接触即停并保持)的目标力，范围约 0.20~0.70(按本机夹爪口径)")
    p.add_argument("--grasp-thresh", type=float, default=0.3,
                   help="模型夹爪值≥此阈值判为闭合(默认 0.5)，调低(如 0.3)可更早触发抓取")
    p.add_argument("--hold-on-grasp", action="store_true",
                   help="夹爪 0/1 跳变时手臂先停住(等本段 join 到位)再 wait 夹爪完成→才进入下一轮，"
                        "避免边夹边动。配 --blocking 最稳。")
    p.add_argument("--dynamics", type=float, default=0.2, help="relative_dynamics_factor")
    p.add_argument("--vel-margin", type=float, default=0.4,
                   help="via 速度相对上限的余量(越低运动速度离 max 越远 → override 越少 -100)")
    p.add_argument("--execute", action="store_true", help="真机执行(默认空跑只 infer 不下发)")
    p.add_argument("--blocking", action="store_true",
                   help="阻塞式 chunk 执行：下发后 join 等整段走完(臂停稳)→再取 obs→再推理→再执行。"
                        "消除异步抢占导致的回撤/倒带，obs 在分布内；代价是段间小停顿。")
    p.add_argument("--align-start", action="store_true",
                   help="相位对齐：从 chunk 中与当前真实关节最近的路点起步(跳过因 infer 延迟已走过的"
                        "前缀)，补偿延迟、消除起步回撤。主要对异步模式有效；阻塞模式臂已停稳几乎无影响。")
    p.add_argument("--align-window", type=int, default=8,
                   help="--align-start 只在 chunk 前这么多个(降采样后)路点里找最近点，防折返误匹配")
    p.add_argument("--dump-obs", action="store_true", help="每次推理把 obs(图像+state)落盘到 obs_dump/ 供检查")
    p.add_argument("--model", type=int, default=0, help="select model for testing")
    p.add_argument("--init-parquet",
                   default="~/lerobot_data/clean_the_desktop_1_v21/fr3_gello_dual_arm/"
                           "clean_the_desktop_1/data/chunk-000/episode_000000.parquet",
                   help="启动时把真机归位到此 lerobot episode 前若干帧 state 均值位姿")
    p.add_argument("--init-frames", type=int, default=5, help="取 parquet 前 N 帧 state 求均值作为初始位姿")
    p.add_argument("--init-dynamics", type=float, default=0.1, help="归位运动的 relative_dynamics_factor(保守慢速)")
    p.add_argument("--timeout", type=float, default=15.0, help="单段归位 join_motion 超时(s)")
    p.add_argument("--max-recover", type=int, default=1,
                   help="连续多少轮出现'可恢复'错误(非碰撞的瞬时 glitch)就判定持续异常 → 安全停机")
    p.add_argument("--skip-init", action="store_true", help="跳过启动归位，直接推理")
    p.add_argument("--compliant", action="store_true",
                   help="柔顺/阻抗模式：降关节刚度+提高碰撞阈值，使臂碰到桌面让位、不报红灯(仍用 "
                        "JointWaypointMotion)。!! 会削弱碰撞 SafetyStop，阈值/刚度按需调")
    p.add_argument("--joint-stiffness", type=float, nargs=7,
                   default=[1500, 1500, 1500, 1000, 800, 600, 400],
                   help="--compliant 时关节刚度 N·m/rad(libfranka 默认约 3000/2500/2000)；越小越软越让位")
    p.add_argument("--collision-torque", type=float, nargs=7,
                   default=[40, 40, 38, 38, 30, 25, 20],
                   help="--compliant 时各关节外力矩 reflex 阈值 N·m(默认约 20/18/14/12)；越大越容忍接触不红灯")
    p.add_argument("--collision-force", type=float, nargs=6,
                   default=[40, 40, 40, 40, 40, 40],
                   help="--compliant 时笛卡尔 reflex 阈值[Fx Fy Fz Tx Ty Tz] N/N·m(默认约 20/25)；越大越容忍")
    args = p.parse_args()

    if args.model == 0:
        args.server_host = args.server_host0
        client = WebsocketClientPolicy(args.server_host)
    else:
        args.server_host = args.server_host1
        client = WebsocketClientPolicy(args.server_host, args.server_port)
    # client = WebsocketClientPolicy(args.server_host)
    # client = WebsocketClientPolicy(args.server_host, args.server_port)
    left = Robot(args.left_host)
    right = Robot(args.right_host)
    left_gripper = Gripper(args.left_gripper_host or args.left_host)
    right_gripper = Gripper(args.right_gripper_host or args.right_host)
    left.recover_from_errors()
    right.recover_from_errors()
    left.relative_dynamics_factor = args.dynamics
    right.relative_dynamics_factor = args.dynamics

    if args.compliant and args.execute:
        # 柔顺模式：① set_joint_impedance 降关节刚度→碰到桌面关节让位(不死守位置，无大力矩堆积)；
        # ② set_collision_behavior 提高 reflex 阈值→轻触桌面不报红灯。仍用 JointWaypointMotion，不换运动类型。
        # !! 这会削弱前面加的碰撞 SafetyStop：阈值以下的接触都不再 reflex/停机。请把阈值调到
        #    “能容忍桌面轻触、又能拦住真撞”的中间值；刚度越低越软但自由空间跟踪也越松(可能下垂/滞后)。
        for nm, robot in (("L", left), ("R", right)):
            try:
                robot.set_joint_impedance(list(args.joint_stiffness))
                robot.set_collision_behavior(list(args.collision_torque), list(args.collision_force))
                print(f"[compliant] {nm} 关节刚度={args.joint_stiffness} "
                      f"力矩阈值={args.collision_torque} 力阈值={args.collision_force}")
            except Exception as e:
                print(f"[compliant] {nm} 设置失败: {type(e).__name__}: {e}")

    caps = open_cameras(args)
    # 三路相机并行取像：各相机独立 pipeline，分线程同时读 → 取像耗时从 3×单帧(串行)降到 ≈1×单帧
    cam_pool = ThreadPoolExecutor(max_workers=len(caps))

    # 推理前先把真机+夹爪归位到数据集 episode 的起始位姿，保证每次起点一致
    init16 = None
    if not args.skip_init:
        init16 = load_init_state(args.init_parquet, args.init_frames)
        print(f"[init] 目标位姿 L={np.round(init16[0:7],3).tolist()} Lgrip={init16[7]:.2f} | "
              f"R={np.round(init16[8:15],3).tolist()} Rgrip={init16[15]:.2f}")
        if args.execute:
            goto_init(left, right, left_gripper, right_gripper, init16, args)
            # 归位用过 init_dynamics，恢复回主循环的 dynamics
            left.relative_dynamics_factor = args.dynamics
            right.relative_dynamics_factor = args.dynamics
            print("[init] 归位完成")
        else:
            print("[init] 空跑(无 --execute)：只读位姿不下发")

    dt = 1.0 / args.hz
    step_n = max(1, args.exec_every)
    # 路点间隔 = 模型相邻帧的真实时间 = step_n/hz。绝不再 ×10：旧的 ×10 把 via 速度压成 1/10，
    # 整个 chunk 要 ~10s 才走完，而 replan 每 ~1s 就接管 → 每段只执行了开头一小截(J7 的"探出去")，
    # "收回"那部分永远没跑到 → 状态被反馈成单向更偏 → 单关节单向漂移(runaway)。去掉后 chunk
    # 执行时长 ≈ actions/hz，与重规划周期对齐，每段能跑到模型的"收回"，闭环正反馈被打断。
    period = step_n * dt
    cap_l = vel_cap(left, args.dynamics, args.vel_margin)
    cap_r = vel_cap(right, args.dynamics, args.vel_margin)
    # 用归位后的夹爪态做初值，避免第一段重复下发 move_async(阻塞~1s)
    last_lg = None if init16 is None else int(round(float(np.clip(init16[7], 0.0, 1.0))))
    last_rg = None if init16 is None else int(round(float(np.clip(init16[15], 0.0, 1.0))))
    # 夹爪宽度缓存：宽度走慢速通道、读一次较贵；夹爪不动时宽度不变，沿用缓存即可。
    # gw_dirty[nm]=True 表示刚下发过夹爪移动/首次→下次 read_state 重读真实宽度，之后保持缓存。
    gw_cache = {"L": None, "R": None}
    gw_dirty = {"L": True, "R": True}
    # horizon vs 重规划周期：horizon≥replan 才是真正的 receding-horizon(臂未走完就被接管，无停顿)；
    # horizon<replan 则臂会走完整段、末点 via=0 刹停、再干等下一次推理 → 走停顿挫。开机就报出来。
    n_wp = len(range(0, args.actions_per_query, step_n))
    horizon_s = max(0, n_wp - 1) * period
    replan_s = max(1, args.replan_every) * dt
    aligned = "[对齐]" if horizon_s >= replan_s - period - 1e-9 else "[!! horizon<replan：会走停顿挫]"
    print(f"路点间隔 period={period:.3f}s | 执行horizon={n_wp}点≈{horizon_s:.2f}s vs 重规划周期≈{replan_s:.2f}s {aligned}")
    print(f"via 速度上限 左={np.round(cap_l,2)} 右={np.round(cap_r,2)} rad/s")

    def read_state():
        # 夹爪宽度：只在刚动过(gw_dirty)或首次时读真实值(慢速通道)，否则沿用缓存(没动→宽度不变)
        for nm, g in (("L", left_gripper), ("R", right_gripper)):
            if gw_dirty[nm] or gw_cache[nm] is None:
                gw_cache[nm] = g.width
                gw_dirty[nm] = False
        q = qpos(left, right, gw_cache["L"], gw_cache["R"])
        q[7] = 1.0 - q[7] / args.gripper_max_width
        q[15] = 1.0 - q[15] / args.gripper_max_width
        q[[7, 15]] = np.clip(q[[7, 15]], 0.0, 1.0)
        return q

    def infer_chunk():
        t_a = time.perf_counter()
        # obs 时刻臂速：≈0 说明这一刻臂是停着的(走停占空比问题)，而非传感器延迟
        try:
            vmax_l = float(np.abs(left.current_joint_state.velocity).max())
            vmax_r = float(np.abs(right.current_joint_state.velocity).max())
        except Exception:
            vmax_l = vmax_r = float("nan")
        q = read_state()
        futs = {k: cam_pool.submit(img, v, args.service == "pi05") for k, v in caps.items()}   # 三路并行
        imgs = {k: f.result() for k, f in futs.items()}
        t_cam = time.perf_counter()
        obs = {"images": imgs, "state": q, "prompt": args.prompt}
        out = client.infer(obs)
        t_inf = time.perf_counter()
        chunk = np.asarray(out["actions"], dtype=np.float64)[:, :16]
        if args.dump_obs:
            dump_obs(obs, chunk)
        print(f"new chunk {chunk.shape} | obs时臂速 L={vmax_l:.3f} R={vmax_r:.3f} rad/s "
              f"| 取像={1e3*(t_cam-t_a):.0f}ms infer_wall={1e3*(t_inf-t_cam):.0f}ms "
              f"| server={out.get('server_timing')}")
        return chunk

    def send_chunk(chunk):
        nonlocal last_lg, last_rg
        # 降采样从第 step_n-1 帧起(不取第0帧≈当前位姿的冗余点)，步长 step_n，直到末帧。
        # 每个路点代表「再走 step_n 帧后」的位姿；起步即向前、并把 chunk 末帧纳为最后一点。
        idx = list(range(step_n - 1, min(args.actions_per_query, len(chunk)), step_n))
        pts = chunk[idx]
        grip_futs = []   # [(臂名, 动作, BoolFuture)]，本轮夹爪跳变产生的指令，供 hold 等待
        if args.execute:
            diag_waypoints("L", pts[:, 0:7], period, cap_l, left.current_joint_state.position)
            diag_waypoints("R", pts[:, 8:15], period, cap_r, right.current_joint_state.position)
            # 各臂独立容错：运动中 override 偶发 Ruckig -100(RuntimeError，当前速度/加速度接近上限
            # 时判初始态非法)或 reflex 中止(franky.ControlException，如加速度不连续)。ControlException
            # 是 Python Exception 子类但不是 RuntimeError，所以原来的 except RuntimeError 漏掉它 → 异常
            # 冒到顶、退出时后台控制线程 std::terminate → core dump。用 except Exception 统一兜住(不吞
            # KeyboardInterrupt)。失败就跳过本次接管，旧轨迹继续，绝不让异常杀进程；下一轮用新状态重试，
            # has_errors 统一负责 recover。
            for nm, robot, sl, cap in (("L", left, slice(0, 7), cap_l),
                                       ("R", right, slice(8, 15), cap_r)):
                seg = pts[:, sl]
                if args.align_start:
                    i0 = nearest_start_idx(seg, robot.current_joint_state.position, args.align_window)
                    if i0 > 0 and len(seg) - i0 >= 2:   # 至少留 2 点才够一条 motion
                        print(f"[{nm}] align: 跳过前 {i0} 点，从最近 action 起步")
                        seg = seg[i0:]
                try:
                    robot.move(JointWaypointMotion(build_waypoints(seg, period, cap)),
                               asynchronous=True)
                except Exception as e:
                    hit = fatal_reflex(robot)
                    if hit:   # 真碰撞/超力/超限/急停 → 立刻停，绝不跳过后续 recover 硬撞
                        raise SafetyStop(f"[{nm}] 下发时检测到真实 reflex/碰撞: {hit}") from e
                    print(f"[{nm}] override 失败(可恢复 glitch)，跳过本次: {type(e).__name__}: {e}")
            # 夹爪：取本段末态过阈值→0/1，只在跳变时下发(指令有 ~1s 往返开销，不能每帧调)。
            # 闭合用 grasp_async(力控：夹到接触即停并保持 grasp_force，比 move 到 0 宽更可靠)，
            # epsilon_outer 放到最大宽度→任意物体宽度都判成功、不会因夹不到 0 而报错；张开用 move。
            # 返回本次跳变产生的 future，供 --hold-on-grasp 在臂到位后 wait 等夹爪真正完成。
            lg = 1 if float(pts[-1, 7]) >= args.grasp_thresh else 0
            rg = 1 if float(pts[-1, 15]) >= args.grasp_thresh else 0
            new_last = {"L": last_lg, "R": last_rg}
            for nm, gripper, val, last in (("L", left_gripper, lg, last_lg),
                                           ("R", right_gripper, rg, last_rg)):
                if val == last:
                    continue
                try:
                    if val == 1:   # 闭合：力控抓取
                        fut = gripper.grasp_async(0.0, args.gripper_speed, args.grasp_force,
                                                  0.005, args.gripper_max_width)
                    else:          # 张开：到 gripper_open_width(略低于物理上限，不顶死硬限位)
                        fut = gripper.move_async(args.gripper_open_width, args.gripper_speed)
                    grip_futs.append((nm, "抓取" if val == 1 else "张开", fut))
                    gw_dirty[nm] = True       # 夹爪动了→下次 read_state 重读真实宽度
                    new_last[nm] = val        # 只有成功下发才记新目标
                except Exception as e:
                    # 下发失败(如 move 到极限收不敛)：不更新 last → 下一轮自动重试，绝不假装已到位
                    print(f"[{nm}] 夹爪下发失败，保持旧目标下轮重试: {type(e).__name__}: {e}")
            last_lg, last_rg = new_last["L"], new_last["R"]
        return len(pts), grip_futs

    try:
        # 两种执行模式：
        #  --blocking 阻塞式(同步)：取obs→推理→下发→join 等整段走完(臂停稳)→再取obs。无抢占
        #    →无倒带回撤；obs 在臂静止时采集→在分布内；段间有推理+小停顿。VLA 常用、最稳。
        #  默认 异步 receding-horizon：臂全程不停，每 replan_period 用运动中的实时 obs 推理新
        #    chunk，franky updateMotion 从当前 pos/vel 抢占接管→无段间停顿，但抢占点会因 infer
        #    延迟把绝对路点重锚到滞后位置→回撤/抖动(见排查)。两者用同一 send_chunk 下发。
        replan_period = max(1, args.replan_every) * dt
        mode = "blocking 同步阻塞" if args.blocking else f"async 异步 replan_period={replan_period:.3f}s"
        print(f"执行模式: {mode}")
        step = 0
        consec_recover = 0   # 连续出现可恢复错误的轮数；干净一轮清零，超 max_recover 即停机
        while args.steps <= 0 or step < args.steps:
            t0 = time.perf_counter()
            if args.execute and (left.has_errors or right.has_errors):
                arms_in_err = []
                for nm, robot in (("L", left), ("R", right)):
                    if not robot.has_errors:
                        continue
                    hit = fatal_reflex(robot)
                    if hit:   # 真碰撞/超力/超限/急停 → 立刻安全停机，绝不 recover 重新硬撞
                        raise SafetyStop(f"[{nm}] 真实 reflex/碰撞/急停: {hit}")
                    arms_in_err.append((nm, robot))
                # 走到这里都是可恢复的瞬时 glitch(异步抢占)：recover 重试，但连续超 max_recover 就停机
                consec_recover += 1
                if consec_recover > args.max_recover:
                    raise SafetyStop(f"连续 {consec_recover} 轮可恢复错误(>{args.max_recover})，疑似持续异常")
                for nm, robot in arms_in_err:
                    print(f"[{nm}] 可恢复错误 recover({consec_recover}/{args.max_recover}): "
                          f"{robot.state.current_errors}")
                    robot.recover_from_errors()
            else:
                consec_recover = 0
            chunk = infer_chunk()          # 阻塞模式此刻臂已停稳(obs时臂速≈0)；异步模式是运动中读
            _, grip_futs = send_chunk(chunk)   # 下发本段(两臂并行 async move)；grip_futs=本轮夹爪跳变
            if args.blocking and args.execute:
                # 等两臂把本段走完(末点 via=0→停稳)再回顶取新 obs。不 busy_wait；
                # join 超时按可恢复处理(继续)；但若 join 抛出且是真 reflex/碰撞 → 立刻停机。
                for nm, robot in (("L", left), ("R", right)):
                    try:
                        if not robot.join_motion(args.timeout):
                            print(f"[{nm}] join 超时({args.timeout}s)，继续")
                    except Exception as e:
                        hit = fatal_reflex(robot)
                        if hit:   # 阻塞模式下真碰撞多半在 join 这里冒出来 → 立刻停
                            raise SafetyStop(f"[{nm}] join 时检测到真实 reflex/碰撞: {hit}") from e
                        print(f"[{nm}] join 异常(可恢复)，跳过: {type(e).__name__}: {e}")
            else:
                dt_used = time.perf_counter() - t0
                busy_wait(max(replan_period - dt_used, 0.0))
            # hold-on-grasp：此刻臂已到位(blocking 下已 join 停稳)，等夹爪真正夹紧/张开完成再进下一轮，
            # 避免"边夹边动"。臂保持不动是因为没有下发新 arm motion，旧段已走完(末点 via=0)。
            if args.hold_on_grasp and args.execute and grip_futs:
                for nm, act, fut in grip_futs:
                    try:
                        ok = fut.wait(args.timeout)
                        print(f"[{nm}] hold 等夹爪{act} done={ok}")
                    except Exception as e:
                        print(f"[{nm}] 夹爪 wait 异常: {type(e).__name__}: {e}")
            print(f"step {step} cycle={time.perf_counter()-t0:.3f}s "
                  f"{'[blocking]' if args.blocking else '[async]'}")
            step += 1
            # break  # 测试一轮就停止，正式跑时去掉

    except SafetyStop as e:
        print(f"\n!! 安全停机(真实碰撞/超力/超限/急停或持续异常): {e}")
    finally:
        if args.execute:
            for r in (left, right, left_gripper, right_gripper):
                try:
                    r.stop()
                except Exception as e:
                    print("stop 异常:", repr(e))
        cam_pool.shutdown(wait=False)
        for cap in caps.values():
            cap.release()


if __name__ == "__main__":
    main()