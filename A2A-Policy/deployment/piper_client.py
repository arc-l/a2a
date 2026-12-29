#!/usr/bin/env python3
r"""Robot-side client for an AgileX Piper arm with two Intel RealSense cameras.

Captures the head (camera_0) and wrist (camera_1) images and the joint state,
sends them with the current task instruction to ``policy_server.py``, and
executes the returned joint-space action chunk.

Multi-phase tasks (e.g. pick, then place) are driven by an operator: between
chunks, press Enter to execute the chunk, ``1``/``2`` to switch the instruction
to phase 1/2 for the next request (the chunk is not executed), or ``q`` to quit.

Requires ``pyrealsense2`` and ``piper_sdk`` (``--dry_run`` prints commands
instead of moving the arm).

Example:
    python deployment/piper_client.py --server tcp://<server-ip>:5556 \
        --task_stage_1 "pick the cup" --task_stage_2 "place the cup on the coaster" \
        --camera0_serial <head-camera-serial> --camera1_serial <wrist-camera-serial> \
        --can_name can0 --chunk_steps 8
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from piper_joint_utils import denormalize_piper_joints, normalize_piper_joints  # noqa: E402

INITIAL_JOINT_RAW7 = np.asarray([0, 0, 0, 0, 0, 0, 60000], dtype=np.float32)


def encode_jpeg(image_bgr: np.ndarray, quality: int) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf).decode("utf-8")


class RealSenseCamera:
    def __init__(self, serial: str, capture_w: int, capture_h: int, out_w: int, out_h: int, fps: int):
        import pyrealsense2 as rs
        self.size = (out_w, out_h)
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, capture_w, capture_h, rs.format.bgr8, fps)
        self.pipeline.start(cfg)

    def warmup(self, n: int = 10) -> None:
        for _ in range(n):
            self.read_bgr()

    def read_bgr(self) -> np.ndarray:
        color = self.pipeline.wait_for_frames(timeout_ms=5000).get_color_frame()
        if color is None:
            raise RuntimeError("no RealSense color frame")
        image = np.asanyarray(color.get_data())
        if (image.shape[1], image.shape[0]) != self.size:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        return image

    def close(self) -> None:
        self.pipeline.stop()


class PiperArm:
    """Joint-space control of one Piper arm through ``piper_sdk``."""

    def __init__(self, can_name: str, dry_run: bool):
        self.can_name, self.dry_run = can_name, dry_run
        if dry_run:
            return
        import piper_sdk
        v2 = getattr(piper_sdk, "C_PiperInterface_V2", None)
        v1 = getattr(piper_sdk, "C_PiperInterface", None)
        if v2 is None and v1 is None:
            raise ImportError("piper_sdk provides neither C_PiperInterface_V2 nor C_PiperInterface")
        self.reader = v2(can_name) if v2 is not None else v1(can_name=can_name)
        self.reader.ConnectPort()
        if v1 is not None:
            self.controller = v1(can_name=can_name)
            self.controller.ConnectPort()
            self._enable()
        else:
            self.controller = self.reader

    def _enable(self, timeout: float = 5.0) -> None:
        start = time.time()
        while True:
            info = self.controller.GetArmLowSpdInfoMsgs()
            motors = [getattr(info, f"motor_{i}") for i in range(1, 7)]
            if all(m.foc_status.driver_enable_status for m in motors):
                return
            self.controller.EnableArm(7)
            self.controller.GripperCtrl(0, 1000, 0x01, 0)
            if time.time() - start > timeout:
                raise TimeoutError(f"timed out enabling the arm on {self.can_name}")
            time.sleep(0.5)

    def read_joint_raw7(self) -> np.ndarray:
        if self.dry_run:
            return np.zeros(7, dtype=np.float32)
        js = self.reader.GetArmJointMsgs().joint_state
        grip = self.reader.GetArmGripperMsgs().gripper_state
        return np.asarray([js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6,
                           grip.grippers_angle], dtype=np.float32)

    def send_joint_raw7(self, raw: np.ndarray, joint_speed: int, gripper_effort: int) -> None:
        raw = np.asarray(raw, dtype=np.int32).reshape(7)
        if self.dry_run:
            print(f"[dry-run] {self.can_name} <- {raw.tolist()}")
            return
        self.controller.MotionCtrl_2(0x01, 0x01, int(np.clip(joint_speed, 0, 100)))
        self.controller.JointCtrl(*(int(v) for v in raw[:6]))
        self.controller.GripperCtrl(abs(int(np.clip(raw[6], 0, 80000))),
                                    int(np.clip(gripper_effort, 500, 3000)), 0x01, 0)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="tcp://127.0.0.1:5556")
    p.add_argument("--session_id", default="piper")
    p.add_argument("--task_stage_1", required=True, help="instruction for phase 1")
    p.add_argument("--task_stage_2", default=None, help="instruction for phase 2 (optional)")
    p.add_argument("--mask_prompt_stage_1", default=None,
                   help="grounding prompt for phase 1 (default: the server uses the instruction)")
    p.add_argument("--mask_prompt_stage_2", default=None)
    p.add_argument("--start_stage", type=int, default=1, choices=[1, 2])
    p.add_argument("--camera0_serial", required=True, help="head camera serial number")
    p.add_argument("--camera1_serial", required=True, help="wrist camera serial number")
    p.add_argument("--capture_width", type=int, default=640)
    p.add_argument("--capture_height", type=int, default=480)
    p.add_argument("--width", type=int, default=320, help="frame size sent to the server")
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--camera_fps", type=int, default=30)
    p.add_argument("--jpeg_quality", type=int, default=85)
    p.add_argument("--can_name", default="can0")
    p.add_argument("--execute_hz", type=float, default=5.0)
    p.add_argument("--chunk_steps", type=int, default=8,
                   help="execute the first N actions of each chunk, then request a new one (0 = whole chunk)")
    p.add_argument("--joint_speed", type=int, default=30)
    p.add_argument("--gripper_effort", type=int, default=1000)
    p.add_argument("--request_timeout_ms", type=int, default=15000)
    p.add_argument("--max_chunks", type=int, default=0, help="stop after N chunks (0 = no limit)")
    p.add_argument("--init_settle_seconds", type=float, default=5.0)
    p.add_argument("--no_confirm", action="store_true",
                   help="execute every chunk without waiting for Enter")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args(argv)


def ask(stage: int, label: dict, n_steps: int, chunk_idx: int) -> str:
    keys = "Enter=execute  " + ("1/2=switch phase  " if 2 in label else "") + "q=quit"
    try:
        ans = input(f"chunk {chunk_idx} | phase {stage}: {label[stage]!r} | {n_steps} steps | {keys}: ")
    except EOFError:
        return "quit"
    ans = ans.strip().lower()
    if ans in {"q", "quit", "exit"}:
        return "quit"
    if ans in {"1", "2"} and int(ans) in label:
        return f"stage{ans}"
    return "exec"


def main(argv=None) -> None:
    args = parse_args(argv)
    label = {1: args.task_stage_1}
    prompts = {1: args.mask_prompt_stage_1}
    if args.task_stage_2:
        label[2] = args.task_stage_2
        prompts[2] = args.mask_prompt_stage_2
    stage = args.start_stage if args.start_stage in label else 1

    head = RealSenseCamera(args.camera0_serial, args.capture_width, args.capture_height,
                           args.width, args.height, args.camera_fps)
    wrist = RealSenseCamera(args.camera1_serial, args.capture_width, args.capture_height,
                            args.width, args.height, args.camera_fps)
    head.warmup()
    wrist.warmup()
    arm = PiperArm(args.can_name, args.dry_run)

    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, args.request_timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, args.request_timeout_ms)
    socket.connect(args.server)

    arm.send_joint_raw7(INITIAL_JOINT_RAW7, args.joint_speed, args.gripper_effort)
    time.sleep(args.init_settle_seconds)

    reset, chunk_idx = True, 0
    try:
        while True:
            # The first request uses the commanded initial pose as the state.
            joints = INITIAL_JOINT_RAW7.copy() if reset else arm.read_joint_raw7()
            request = {
                "session_id": args.session_id, "reset": reset, "task_instruction": label[stage],
                "obs": {"camera_0": encode_jpeg(head.read_bgr(), args.jpeg_quality),
                        "camera_1": encode_jpeg(wrist.read_bgr(), args.jpeg_quality),
                        "observation_state": normalize_piper_joints(joints).reshape(7).tolist()},
            }
            if prompts.get(stage):
                request["mask_prompt"] = prompts[stage]
            socket.send_json(request)
            response = socket.recv_json()
            if not response.get("ok", False):
                raise RuntimeError(f"server error: {response}")
            chunk = np.asarray(response["action_chunk"], dtype=np.float32)
            if chunk.ndim != 2 or chunk.shape[1] != 7:
                raise ValueError(f"expected a (T, 7) action chunk, got {chunk.shape}")
            raw = np.rint(denormalize_piper_joints(chunk)).astype(np.int32)
            if args.chunk_steps > 0:
                raw = raw[:args.chunk_steps]

            decision = "exec" if args.no_confirm else ask(stage, label, len(raw), chunk_idx)
            if decision == "quit":
                break
            if decision.startswith("stage"):
                stage = int(decision[-1])
                continue
            for action in raw:
                arm.send_joint_raw7(action, args.joint_speed, args.gripper_effort)
                if args.execute_hz > 0:
                    time.sleep(1.0 / args.execute_hz)
            reset = False
            chunk_idx += 1
            if 0 < args.max_chunks <= chunk_idx:
                break
    finally:
        socket.close(0)
        context.term()
        head.close()
        wrist.close()


if __name__ == "__main__":
    main()
