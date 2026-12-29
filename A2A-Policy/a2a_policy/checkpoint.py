"""Checkpoint I/O and model construction from saved training arguments.

A checkpoint is a ``torch.save`` dict with
    model_state_dict    trainable weights only (frozen DINOv2 / MiniLM /
                        A2A-GroundingModel weights are not saved)
    optimizer_state_dict
    action_normalizer   {"action_min", "action_max", "scale", "offset"}
    args                the training arguments (``vars(argparse.Namespace)``)
    step, epoch
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from .model import OBS_MODES, A2APolicy


def parse_color(value) -> tuple[float, float, float]:
    if isinstance(value, str):
        value = [float(c) for c in value.split(",")]
    return tuple(float(c) for c in value)


def build_policy(args: dict, inference: bool = False, num_inference_steps: Optional[int] = None,
                 grounding_checkpoint: Optional[str] = None, grounding_encoder=None) -> A2APolicy:
    """Build an :class:`A2APolicy` from training arguments.

    ``num_inference_steps`` / ``grounding_checkpoint`` override the stored values
    (e.g. when the grounding checkpoint lives elsewhere at test time).
    """
    a = dict(args)
    if a["obs_mode"] not in OBS_MODES:
        raise ValueError(f"unsupported obs_mode {a['obs_mode']!r}")
    return A2APolicy(
        obs_mode=a["obs_mode"],
        action_dim=int(a["action_dim"]), horizon=int(a["horizon"]),
        state_dim=int(a["state_dim"]), t_obs=int(a["t_obs"]), n_cams=2,
        d_model=int(a["d_model"]), n_encoder_layers=int(a["n_encoder_layers"]),
        n_heads=int(a["n_heads"]), dim_feedforward=int(a["dim_feedforward"]),
        dropout=0.0 if inference else float(a["dropout"]),
        pool_size=int(a["pool_size"]),
        dino_model=a["dino_model"],
        dino_input_resolution=int(a["dino_input_resolution"]),
        freeze_dino=bool(int(a["freeze_dino"])),
        grounding_checkpoint=grounding_checkpoint or a.get("grounding_checkpoint", ""),
        grounding_resolution=int(a["grounding_resolution"]),
        score_threshold=float(a["score_threshold"]),
        mask_threshold=float(a["mask_threshold"]),
        grounding_encoder=grounding_encoder,
        head_depth=int(a["head_depth"]), head_width=int(a["head_width"]),
        num_train_timesteps=int(a["num_train_timesteps"]),
        num_inference_steps=int(num_inference_steps or a["num_inference_steps"]),
        overlay_alpha=float(a["overlay_alpha"]),
        overlay_color=parse_color(a["overlay_color"]),
    )


def trainable_state_dict(model: A2APolicy) -> dict:
    skip = model.frozen_prefixes()
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if not k.startswith(skip)}


def save_checkpoint(path: Path, model: A2APolicy, optimizer, action_normalizer: dict,
                    args: dict, step: int, epoch: int, extra: Optional[dict] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": trainable_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "action_normalizer": action_normalizer,
        "args": dict(args),
        "step": int(step),
        "epoch": int(epoch),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_trainable_state(model: A2APolicy, state: dict) -> None:
    """Load saved trainable weights; every non-frozen key must match."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(model.frozen_prefixes())]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")


def load_policy(checkpoint: str, device: torch.device | str = "cuda",
                num_inference_steps: Optional[int] = None,
                grounding_checkpoint: Optional[str] = None) -> tuple[A2APolicy, dict]:
    """Load a checkpoint for inference. Returns ``(model, payload)``."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_policy(payload["args"], inference=True, num_inference_steps=num_inference_steps,
                         grounding_checkpoint=grounding_checkpoint)
    load_trainable_state(model, payload["model_state_dict"])
    return model.to(device).eval(), payload


__all__ = ["build_policy", "load_policy", "load_trainable_state", "save_checkpoint",
           "trainable_state_dict", "parse_color"]
