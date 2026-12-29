"""Window dataset over a multitask zarr replay buffer.

Expected layout (written by ``scripts/convert_libero_to_zarr.py`` or
``scripts/convert_phased_demos_to_zarr.py``)::

    <root>/
      replay_buffer.zarr/
        data/camera_0           (N, H, W, 3) uint8    third-person / head view
        data/camera_1           (N, H, W, 3) uint8    wrist view
        data/observation_state  (N, state_dim) float32
        data/action             (N, action_dim) float32
        data/task_id            (N, 1) int
        data/phase_id           (N, 1) int            0 when tasks have no phases
        meta/episode_ends       (E,) int64
      metadata.json             {"phase_slots": [{"global_task_id", "instruction",
                                                  "grounding_prompt", ...}, ...]}
      replay_buffer_affordance_masks.zarr/          (optional, scripts/precompute_masks.py)
        masks                   (N, n_cams, H, W) uint8 in {0, 255}
        scores                  (N, n_cams) float32   top-1 instance score

Each item is one time step ``t`` of one episode:
    images             (t_obs, n_cams, H, W, 3) uint8   frames t-t_obs+1 .. t
    state_history      (t_obs, state_dim) float32
    action_chunk_norm  (horizon, action_dim) float32 in [-1, 1], actions t .. t+horizon-1
    instruction        str
    affordance_mask    (t_obs, n_cams, H, W) uint8      only with a mask zarr
    affordance_score   (t_obs, n_cams) float32          only if the mask zarr has scores
Indices before the episode start / after its end are clamped to the boundary.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

N_CAMS = 2
DEFAULT_MASK_ZARR = "replay_buffer_affordance_masks.zarr"


class ActionNormalizer:
    """Per-dimension min/max normalization to [-1, 1]."""

    def __init__(self, action_min: np.ndarray, action_max: np.ndarray):
        action_min = np.asarray(action_min, dtype=np.float32)
        action_max = np.asarray(action_max, dtype=np.float32)
        action_range = action_max - action_min
        action_range[action_range < 1e-6] = 2.0
        self.action_min = action_min
        self.action_max = action_max
        self.scale = 2.0 / action_range
        self.offset = -1.0 - self.scale * action_min

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return x.astype(np.float32) * self.scale + self.offset

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        return (x.astype(np.float32) - self.offset) / self.scale

    def state_dict(self) -> dict:
        return {"action_min": self.action_min.copy(), "action_max": self.action_max.copy(),
                "scale": self.scale.copy(), "offset": self.offset.copy()}

    @classmethod
    def from_state_dict(cls, state: dict) -> "ActionNormalizer":
        return cls(np.asarray(state["action_min"], dtype=np.float32),
                   np.asarray(state["action_max"], dtype=np.float32))


def load_task_table(metadata_path: Path) -> list[dict]:
    """Read ``phase_slots`` from metadata.json (one entry per instruction slot)."""
    with open(metadata_path) as f:
        meta = json.load(f)
    slots = meta.get("phase_slots", [])
    if not slots:
        raise FileNotFoundError(f"no 'phase_slots' in {metadata_path}")
    return slots


@dataclass(frozen=True)
class _Window:
    start: int
    end: int
    t: int
    task_id: int
    phase_id: int


def _crop_right_and_resize(image: np.ndarray, ratio: float, resample) -> np.ndarray:
    """Drop the right ``ratio`` of the image and resize back to the original size."""
    h, w = image.shape[:2]
    kept_w = max(1, int(round(w * (1.0 - ratio))))
    if kept_w == w:
        return image
    out = np.asarray(Image.fromarray(image[:, :kept_w]).resize((w, h), resample=resample),
                     dtype=image.dtype)
    if image.ndim == 3 and out.ndim == 2:
        out = np.repeat(out[..., None], image.shape[2], axis=-1)
    return out


class AffordanceWindowDataset(Dataset):
    def __init__(
        self,
        zarr_root: str,
        split: str = "train",
        t_obs: int = 2,
        horizon: int = 16,
        val_ratio: float = 0.05,
        seed: int = 42,
        camera0_crop_right_ratio: float = 0.0,
        mask_zarr: Optional[str] = None,
    ):
        if split not in {"train", "val"}:
            raise ValueError(f"unknown split {split!r}")
        if not 0.0 <= camera0_crop_right_ratio < 1.0:
            raise ValueError("camera0_crop_right_ratio must be in [0, 1)")
        self.t_obs = int(t_obs)
        self.horizon = int(horizon)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)
        self.camera0_crop_right_ratio = float(camera0_crop_right_ratio)

        import zarr  # imported lazily so evaluation-only installs do not need it

        root = Path(zarr_root)
        if not (root / "replay_buffer.zarr").exists():
            raise FileNotFoundError(f"{root}/replay_buffer.zarr not found")
        self.root = zarr.open(str(root / "replay_buffer.zarr"), mode="r")
        n_frames = int(self.root["data"]["camera_0"].shape[0])

        self.masks = None
        self.scores = None
        if mask_zarr is not None:
            mask_path = Path(mask_zarr)
            if not mask_path.is_absolute():
                mask_path = root / mask_path
            mask_root = zarr.open(str(mask_path), mode="r")
            self.masks = mask_root["masks"]
            if "scores" in mask_root:
                self.scores = mask_root["scores"]
            if int(self.masks.shape[0]) != n_frames:
                raise RuntimeError(
                    f"mask zarr has {self.masks.shape[0]} frames, image zarr has {n_frames}")

        self.instructions = {int(s["global_task_id"]): s["instruction"]
                             for s in load_task_table(root / "metadata.json")}
        self._build_index()
        self.windows = self.train_windows if split == "train" else self.val_windows
        self.action_normalizer = self._fit_action_normalizer()

    def _build_index(self) -> None:
        ends = np.asarray(self.root["meta"]["episode_ends"][:], dtype=np.int64)
        task_ids = np.asarray(self.root["data"]["task_id"][:, 0], dtype=np.int64)
        phase_ids = np.asarray(self.root["data"]["phase_id"][:, 0], dtype=np.int64)
        episodes, start = [], 0
        for end in ends.tolist():
            episodes.append((start, end, int(task_ids[start]), int(phase_ids[start])))
            start = end

        # Hold out val_ratio of the episodes of every task (at least one).
        rng = random.Random(self.seed)
        per_task: dict[int, list[int]] = {}
        for idx, ep in enumerate(episodes):
            per_task.setdefault(ep[2], []).append(idx)
        val_ids: set[int] = set()
        for ep_ids in per_task.values():
            rng.shuffle(ep_ids)
            val_ids.update(ep_ids[:max(1, int(round(len(ep_ids) * self.val_ratio)))])

        self.train_windows: List[_Window] = []
        self.val_windows: List[_Window] = []
        for idx, (s, e, task_id, phase_id) in enumerate(episodes):
            target = self.val_windows if idx in val_ids else self.train_windows
            target.extend(_Window(s, e, t, task_id, phase_id) for t in range(s, e))

    def _fit_action_normalizer(self) -> ActionNormalizer:
        """Fit min/max on the frame range spanned by the training episodes."""
        if not self.train_windows:
            raise RuntimeError("no training windows")
        lo = min(w.start for w in self.train_windows)
        hi = max(w.end for w in self.train_windows)
        actions = np.asarray(self.root["data"]["action"][lo:hi], dtype=np.float32)
        return ActionNormalizer(actions.min(axis=0), actions.max(axis=0))

    def get_action_normalizer_state(self) -> dict:
        return self.action_normalizer.state_dict()

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        w = self.windows[index]
        data = self.root["data"]
        past = [max(w.t - k, w.start) for k in range(self.t_obs - 1, -1, -1)]
        future = [min(w.t + k, w.end - 1) for k in range(self.horizon)]
        crop = self.camera0_crop_right_ratio

        cam0 = np.stack([np.asarray(data["camera_0"][i], dtype=np.uint8) for i in past])
        if crop > 0:
            cam0 = np.stack([_crop_right_and_resize(f, crop, Image.BILINEAR) for f in cam0])
        cam1 = np.stack([np.asarray(data["camera_1"][i], dtype=np.uint8) for i in past])
        sample = {
            "images": np.stack([cam0, cam1], axis=1),               # (t_obs, 2, H, W, 3)
            "state_history": np.asarray(data["observation_state"][past], dtype=np.float32),
            "action_chunk_norm": self.action_normalizer.normalize(
                np.asarray(data["action"][future], dtype=np.float32)).astype(np.float32),
            "instruction": self.instructions[w.task_id],
            "task_id": w.task_id,
            "phase_id": w.phase_id,
        }
        if self.masks is not None:
            mask = np.stack([np.asarray(self.masks[i], dtype=np.uint8) for i in past])
            if crop > 0:   # keep the camera-0 mask aligned with the cropped image
                mask = mask.copy()
                for ti in range(mask.shape[0]):
                    mask[ti, 0] = _crop_right_and_resize(mask[ti, 0], crop, Image.NEAREST)
            sample["affordance_mask"] = mask                        # (t_obs, 2, H, W)
            if self.scores is not None:
                sample["affordance_score"] = np.stack(
                    [np.asarray(self.scores[i], dtype=np.float32) for i in past])
        return sample


def collate(batch: List[dict]) -> dict:
    """Stack samples; instructions stay a list of strings."""
    out = {
        "images": torch.from_numpy(np.stack([s["images"] for s in batch])),
        "state_history": torch.from_numpy(np.stack([s["state_history"] for s in batch])),
        "action_chunk_norm": torch.from_numpy(np.stack([s["action_chunk_norm"] for s in batch])),
        "instructions": [s["instruction"] for s in batch],
        "task_id": torch.tensor([s["task_id"] for s in batch], dtype=torch.long),
        "phase_id": torch.tensor([s["phase_id"] for s in batch], dtype=torch.long),
    }
    if "affordance_mask" in batch[0]:
        out["affordance_mask"] = torch.from_numpy(np.stack([s["affordance_mask"] for s in batch]))
    if "affordance_score" in batch[0]:
        out["affordance_score"] = torch.from_numpy(np.stack([s["affordance_score"] for s in batch]))
    return out


__all__ = ["AffordanceWindowDataset", "ActionNormalizer", "collate", "load_task_table",
           "DEFAULT_MASK_ZARR", "N_CAMS"]
