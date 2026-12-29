"""Conversion between raw AgileX Piper motor units and normalized joint values.

The six arm joints are normalized to [-100, 100] and the gripper to [0, 100]
over the calibration ranges below (LeRobot Piper convention). The converted
Piper demos store states and actions in these normalized units.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

PIPER_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")

# (min, max) in raw motor units.
PIPER_CALIBRATION = {
    "joint1": (-150000, 150000),
    "joint2": (0, 180000),
    "joint3": (-170000, 0),
    "joint4": (-100000, 100000),
    "joint5": (-65000, 65000),
    "joint6": (-100000, 130000),
    "gripper": (0, 68000),
}


def _ranges() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.asarray([PIPER_CALIBRATION[n][0] for n in PIPER_JOINT_NAMES], dtype=np.float64)
    hi = np.asarray([PIPER_CALIBRATION[n][1] for n in PIPER_JOINT_NAMES], dtype=np.float64)
    is_gripper = np.asarray([n == "gripper" for n in PIPER_JOINT_NAMES])
    return lo, hi, is_gripper


def _check(values) -> np.ndarray:
    # Inputs are read as float32 and the arithmetic is done in float64.
    arr = np.asarray(values, dtype=np.float32).astype(np.float64)
    if arr.shape[-1] != len(PIPER_JOINT_NAMES):
        raise ValueError(f"expected last dimension {len(PIPER_JOINT_NAMES)}, got shape {arr.shape}")
    return arr


def normalize_piper_joints(raw_values: Iterable[float] | np.ndarray) -> np.ndarray:
    """Raw motor units -> normalized values (inputs are clipped to the calibration range)."""
    lo, hi, is_gripper = _ranges()
    frac = (np.clip(_check(raw_values), lo, hi) - lo) / (hi - lo)
    return np.where(is_gripper, frac * 100.0, frac * 200.0 - 100.0).astype(np.float32)


def denormalize_piper_joints(norm_values: Iterable[float] | np.ndarray) -> np.ndarray:
    """Normalized values -> raw motor units (inputs are clipped to the normalized range)."""
    lo, hi, is_gripper = _ranges()
    norm = _check(norm_values)
    frac = np.where(is_gripper, np.clip(norm, 0.0, 100.0) / 100.0,
                    (np.clip(norm, -100.0, 100.0) + 100.0) / 200.0)
    return (frac * (hi - lo) + lo).astype(np.float32)


__all__ = ["PIPER_JOINT_NAMES", "PIPER_CALIBRATION", "normalize_piper_joints", "denormalize_piper_joints"]
