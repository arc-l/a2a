#!/usr/bin/env python3
r"""ZMQ inference server for A2A-Policy on the real robot.

Loads any A2A-Policy checkpoint (DP-RGB, UAD-DP, A2A-Explicit, A2A-Implicit);
the observation mode and mask source are read from the checkpoint. For
explicit checkpoints the server runs the mask model online on every frame; an
implicit checkpoint runs A2A-GroundingModel inside the policy on the task
instruction (``--grounding_checkpoint`` overrides the path stored in it).

Request (JSON over a REQ/REP socket)::

    {"session_id": "run_1", "reset": false,
     "task_instruction": "place the cup on the coaster",
     "mask_prompt": "the cup",              # optional, explicit mode; defaults to task_instruction
     "obs": {"camera_0": "<base64 jpeg>",   # head view
             "camera_1": "<base64 jpeg>",   # wrist view
             "observation_state": [7 floats, normalized Piper joints]}}

Response::

    {"ok": true, "session_id": "run_1", "action_chunk": [[...7], ...],
     "n_obs_steps": 2, "n_action_steps": 16, "latency_ms": 41.0}

The returned chunk is in the dataset's action units (normalized Piper joints
for the converted Piper demos); the client converts it to motor commands.

Example:
    python deployment/policy_server.py --checkpoint runs/piper_explicit/checkpoint_final.pt \
        --bind tcp://0.0.0.0:5556 \
        --grounding_checkpoint checkpoints/A2A-GroundingModel.pt
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a2a_policy.checkpoint import load_policy  # noqa: E402
from a2a_policy.grounding import add_mask_args, masker_from_args  # noqa: E402
from a2a_policy.model import MASK_OBS_MODES  # noqa: E402


def decode_jpeg(data: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("failed to decode JPEG payload")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_right_and_resize(rgb: np.ndarray, ratio: float, width: int, height: int) -> np.ndarray:
    if ratio > 0:
        rgb = rgb[:, :max(1, int(round(rgb.shape[1] * (1.0 - ratio))))]
    if (rgb.shape[1], rgb.shape[0]) != (width, height):
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb


class PolicyServer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device(args.device)
        self.model, payload = load_policy(args.checkpoint, self.device,
                                          num_inference_steps=args.num_inference_steps,
                                          grounding_checkpoint=args.grounding_checkpoint or None)
        self.train_args = payload["args"]
        norm = payload["action_normalizer"]
        self.scale = np.asarray(norm["scale"], dtype=np.float32)
        self.offset = np.asarray(norm["offset"], dtype=np.float32)
        self.t_obs = int(self.train_args["t_obs"])
        self.horizon = int(self.train_args["horizon"])
        self.state_dim = int(self.train_args["state_dim"])
        self.width, self.height = args.width, args.height
        self.crop = (float(self.train_args.get("camera0_crop_right_ratio", 0.0))
                     if args.camera0_crop_right_ratio is None else args.camera0_crop_right_ratio)
        self.masker = None
        if self.train_args["obs_mode"] in MASK_OBS_MODES:
            self.masker = masker_from_args(args, self.train_args["mask_source"], args.device)
        self.histories: dict[str, dict[str, deque]] = defaultdict(self._new_history)

    def _new_history(self) -> dict[str, deque]:
        return {k: deque(maxlen=self.t_obs) for k in ("camera_0", "camera_1", "observation_state")}

    def describe(self) -> dict:
        return {"checkpoint": str(self.args.checkpoint), "obs_mode": self.train_args["obs_mode"],
                "mask_source": self.train_args["mask_source"] if self.masker else None,
                "n_obs_steps": self.t_obs, "n_action_steps": self.horizon,
                "image_size": [self.width, self.height], "camera0_crop_right_ratio": self.crop,
                "num_inference_steps": self.model.head.num_inference_steps}

    def _append(self, session: str, request: dict, reset: bool) -> None:
        obs = request["obs"]
        frame = {
            "camera_0": crop_right_and_resize(decode_jpeg(obs["camera_0"]), self.crop, self.width, self.height),
            "camera_1": crop_right_and_resize(decode_jpeg(obs["camera_1"]), 0.0, self.width, self.height),
            "observation_state": np.asarray(obs["observation_state"], dtype=np.float32).reshape(self.state_dim),
        }
        if reset or session not in self.histories:
            self.histories[session] = self._new_history()
        hist = self.histories[session]
        for key, value in frame.items():
            if not hist[key]:                 # pad the history with the first frame
                for _ in range(self.t_obs - 1):
                    hist[key].append(value.copy())
            hist[key].append(value)

    @torch.inference_mode()
    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        session = str(request.get("session_id", "default"))
        reset = bool(request.get("reset", False))
        instruction = request.get("task_instruction")
        if not instruction:
            raise ValueError("task_instruction is required")
        self._append(session, request, reset)
        hist = self.histories[session]
        images = np.stack([np.stack([hist["camera_0"][t], hist["camera_1"][t]]) for t in range(self.t_obs)])
        batch = {
            "images": torch.from_numpy(images[None]).to(self.device),
            "state_history": torch.from_numpy(np.stack(list(hist["observation_state"]))[None]).float().to(self.device),
            "instructions": [instruction],
        }
        if self.masker is not None:
            prompt: Optional[str] = request.get("mask_prompt") or instruction
            flat = [images[t, c] for t in range(self.t_obs) for c in range(2)]
            masks, scores = self.masker(flat, [prompt] * len(flat))
            batch["affordance_mask"] = torch.from_numpy(
                np.stack(masks).reshape(1, self.t_obs, 2, self.height, self.width)).to(self.device)
            batch["affordance_score"] = torch.from_numpy(
                np.asarray(scores, dtype=np.float32).reshape(1, self.t_obs, 2)).to(self.device)
        t0 = time.time()
        pred = self.model.predict_action_chunk(batch)[0].cpu().numpy()
        chunk = (pred - self.offset) / self.scale
        return {"ok": True, "session_id": session, "reset_applied": reset,
                "action_chunk": chunk.astype(np.float32).tolist(),
                "n_obs_steps": self.t_obs, "n_action_steps": self.horizon,
                "latency_ms": (time.time() - t0) * 1000.0}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--bind", default="tcp://0.0.0.0:5556")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_inference_steps", type=int, default=None,
                   help="DDIM steps (default: the checkpoint's value, 8)")
    p.add_argument("--width", type=int, default=320, help="frame width used in training")
    p.add_argument("--height", type=int, default=240, help="frame height used in training")
    p.add_argument("--camera0_crop_right_ratio", type=float, default=None,
                   help="default: the value recorded in the checkpoint")
    # The grounding prompt comes with each request (mask_prompt, else task_instruction).
    add_mask_args(p, prompt_source=False)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    server = PolicyServer(args)
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(args.bind)
    print(json.dumps({"status": "ready", "bind": args.bind, **server.describe()}, indent=2), flush=True)
    try:
        while True:
            request = socket.recv_json()
            try:
                response = server.infer(request)
            except Exception as exc:  # noqa: BLE001  (report errors to the client)
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"error: {response['error']}", flush=True)
            socket.send_json(response)
    finally:
        socket.close(0)
        context.term()


if __name__ == "__main__":
    main()
