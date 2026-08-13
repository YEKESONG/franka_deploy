#!/usr/bin/env python3
import argparse
import glob
import os
import re
import signal
import subprocess
import time


DEFAULT_SERIALS = [
    "349522071247",
    "260322279398",
    "260322279024",
]


def video_nodes(serial):
    nodes = []
    for path in glob.glob(f"/dev/v4l/by-id/*{serial}*"):
        nodes.append(os.path.realpath(path))
    if nodes:
        return sorted(set(nodes))

    try:
        import pyrealsense2 as rs

        ctx = rs.context()
        usb_port = None
        for dev in ctx.query_devices():
            if dev.get_info(rs.camera_info.serial_number) == serial:
                physical_port = dev.get_info(rs.camera_info.physical_port)
                match = re.search(r"/usb\d+/([^/]+)/", physical_port)
                if match:
                    usb_port = match.group(1)
                break
        if usb_port is not None:
            for path in glob.glob("/sys/class/video4linux/video*/device"):
                real_path = os.path.realpath(path)
                if f"/{usb_port}/" in real_path or f"/{usb_port}:" in real_path:
                    nodes.append("/dev/" + path.split("/")[-2])
    except Exception as e:
        print(f"warning: could not map {serial} via pyrealsense2: {e}")

    return sorted(set(nodes))


def holder_pids(nodes):
    pids = set()
    for node in nodes:
        result = subprocess.run(["fuser", node], capture_output=True, text=True, check=False)
        for token in result.stdout.split():
            if token.isdigit():
                pid = int(token)
                if pid != os.getpid():
                    pids.add(pid)
    return sorted(pids)


def print_processes(pids):
    if not pids:
        return
    subprocess.run(["ps", "-o", "pid,cmd", "-p", ",".join(str(pid) for pid in pids)], check=False)


def kill_holders(nodes, force):
    pids = holder_pids(nodes)
    if not pids:
        print("no camera holders")
        return

    print("camera holders:")
    print_processes(pids)
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    time.sleep(2)

    remaining = holder_pids(nodes)
    if remaining and force:
        print("force killing:", remaining)
        for pid in remaining:
            os.kill(pid, signal.SIGKILL)
        time.sleep(1)
    elif remaining:
        print("still holding cameras:", remaining)


def reset_devices(serials, wait_s):
    import pyrealsense2 as rs

    ctx = rs.context()
    found = {dev.get_info(rs.camera_info.serial_number): dev for dev in ctx.query_devices()}
    for serial in serials:
        dev = found.get(serial)
        if dev is None:
            print("not found:", serial)
            continue
        print("hardware reset:", serial, dev.get_info(rs.camera_info.name))
        dev.hardware_reset()

    print(f"waiting {wait_s}s for cameras to re-enumerate")
    time.sleep(wait_s)

    ctx = rs.context()
    print("online cameras:")
    for dev in ctx.query_devices():
        print(dev.get_info(rs.camera_info.serial_number), dev.get_info(rs.camera_info.name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", action="append", default=None)
    parser.add_argument("--wait", type=float, default=8.0)
    parser.add_argument("--no-kill", action="store_true")
    parser.add_argument("--no-reset", action="store_true")
    parser.add_argument("--no-force", action="store_true")
    args = parser.parse_args()

    serials = args.serial or DEFAULT_SERIALS
    nodes = []
    for serial in serials:
        serial_nodes = video_nodes(serial)
        print(serial, serial_nodes)
        nodes.extend(serial_nodes)

    nodes = sorted(set(nodes))
    if not args.no_kill:
        kill_holders(nodes, force=not args.no_force)
    if not args.no_reset:
        reset_devices(serials, args.wait)


if __name__ == "__main__":
    main()
