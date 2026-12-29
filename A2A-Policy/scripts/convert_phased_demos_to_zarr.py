r"""Convert phase-segmented real-robot (AgileX Piper) demonstrations into the zarr
layout read by A2A-Policy.

Each demonstration may be split into phases (e.g. "pick the phone" and "place
the phone on the phone stand"); every (task, phase) pair becomes one
instruction slot with its own ``task_id``, and every phase of every demo
becomes one episode of the replay buffer.

Task config (JSON)::

    {
      "<task_name>": {
        "phased_root": "/path/to/<task>_phased",
        "instructions": ["pick the phone", "place the phone on the phone stand"],
        "grounding_prompts": ["the phone", "the phone stand"]      # optional
      },
      ...
    }

Expected layout of each ``phased_root`` (LeRobot-style recordings, segmented
into phases)::

    metadata/chunk-XXX/episode_NNNNNN.json
        {"source_metadata": ".../<dataset>/metadata/chunk-XXX/episode_NNNNNN.json",
         "phases": [{"phase": 0,
                     "frame_manifest": {
                        "observation.images.top":  {"saved_files": [{"file": "..."}, ...]},
                        "observation.images.hand": {"saved_files": [{"file": "..."}, ...]}}},
                    ...]}
    data/chunk-XXX/episode_NNNNNN_phase<k>.parquet
        columns: observation.state (list), action (list), optional timestamp
    and the frames at <dataset>/frames/chunk-XXX/episode_NNNNNN/<file>

``observation.images.head`` is accepted in place of ``observation.images.top``.
camera_0 is the head (top) view and camera_1 the wrist (hand) view.

Example:
    python scripts/convert_phased_demos_to_zarr.py --task_config piper_tasks.json \
        --output data/piper_4tasks --image_size 320x240
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import cv2
import numpy as np
import pandas as pd
import zarr


class ZarrAppender:
    """Minimal episode-wise writer for ``replay_buffer.zarr``."""

    def __init__(self, path: pathlib.Path, chunk_frames: int = 64):
        self.root = zarr.open(str(path), mode="w")
        self.data = self.root.create_group("data")
        self.chunk = chunk_frames
        self.comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=2)
        self.episode_ends: list[int] = []
        self.n = 0

    def add_episode(self, arrays: dict[str, np.ndarray]) -> None:
        lengths = {len(v) for v in arrays.values()}
        if len(lengths) != 1:
            raise ValueError(f"episode arrays disagree in length: {lengths}")
        for key, value in arrays.items():
            if key not in self.data:
                self.data.create_dataset(key, shape=(0,) + value.shape[1:], dtype=value.dtype,
                                         chunks=(self.chunk,) + value.shape[1:], compressor=self.comp)
            self.data[key].append(value)
        self.n += lengths.pop()
        self.episode_ends.append(self.n)

    def close(self) -> None:
        ee = np.asarray(self.episode_ends, dtype=np.int64)
        self.root.create_group("meta").create_dataset("episode_ends", data=ee, chunks=ee.shape or (1,))


def load_image(path: pathlib.Path, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read frame {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if (image.shape[1], image.shape[0]) != size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def iter_phases(phased_root: pathlib.Path):
    """Yield (episode_stem, phase_idx, parquet_path, phase_info, episode_meta, chunk_name)."""
    for meta_path in sorted((phased_root / "metadata").glob("chunk-*/episode_*.json")):
        meta = json.loads(meta_path.read_text())
        chunk = meta_path.parent.name
        for phase in meta.get("phases", []):
            k = phase["phase"]
            yield (meta_path.stem, k, phased_root / "data" / chunk / f"{meta_path.stem}_phase{k}.parquet",
                   phase, meta, chunk)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_config", required=True)
    p.add_argument("--output", required=True, help="output directory (replay_buffer.zarr + metadata.json)")
    p.add_argument("--image_size", default="320x240", help="WIDTHxHEIGHT of the stored frames")
    p.add_argument("--obs_column", default="observation.state")
    p.add_argument("--action_column", default="action")
    p.add_argument("--limit_per_task", type=int, default=0, help="if > 0, convert at most N episodes per slot")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    width, height = (int(x) for x in args.image_size.split("x"))
    config = json.loads(pathlib.Path(args.task_config).read_text())
    out = pathlib.Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "replay_buffer.zarr"
    if zpath.exists():
        shutil.rmtree(zpath)
    writer = ZarrAppender(zpath)

    slots = []
    for task_name, cfg in config.items():
        root = pathlib.Path(cfg["phased_root"]).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        instructions = cfg["instructions"]
        prompts = cfg.get("grounding_prompts", instructions)
        if len(prompts) != len(instructions):
            raise ValueError(f"{task_name}: one grounding prompt per instruction is required")
        for k, (instr, prompt) in enumerate(zip(instructions, prompts)):
            slots.append({"global_task_id": len(slots), "task_name": task_name, "phase_idx": k,
                          "phase_id": k, "instruction": instr, "grounding_prompt": prompt,
                          "phased_root": str(root)})
    for s in slots:
        print(f"task_id={s['global_task_id']:2d} {s['task_name']} phase={s['phase_idx']} {s['instruction']!r}")

    meta_out = {"image_size": [width, height], "obs_column": args.obs_column,
                "action_column": args.action_column, "phase_slots": slots,
                "episodes": [], "skipped_episodes": []}
    for slot in slots:
        root, n_done = pathlib.Path(slot["phased_root"]), 0
        for stem, k, parquet, phase, ep_meta, chunk in iter_phases(root):
            if k != slot["phase_idx"]:
                continue
            if 0 < args.limit_per_task <= n_done:
                break
            skip = lambda reason: meta_out["skipped_episodes"].append(  # noqa: E731
                {"episode": stem, "phase": k, "reason": reason})
            df = pd.read_parquet(parquet)
            n = len(df)
            if n == 0:
                skip("empty parquet")
                continue
            action = np.asarray(df[args.action_column].tolist(), dtype=np.float32)
            state = np.asarray(df[args.obs_column].tolist(), dtype=np.float32)
            fm = phase["frame_manifest"]
            top = fm.get("observation.images.top", fm.get("observation.images.head", {})).get("saved_files", [])
            hand = fm["observation.images.hand"]["saved_files"]
            if len(top) != n or len(hand) != n:
                skip(f"frame/step mismatch: steps={n} top={len(top)} hand={len(hand)}")
                continue
            # Frames live next to the unsegmented source recording.
            frames_root = pathlib.Path(ep_meta["source_metadata"]).parents[2] / "frames" / chunk / stem
            try:
                cam0 = np.stack([load_image(frames_root / e["file"], (width, height)) for e in top])
                cam1 = np.stack([load_image(frames_root / e["file"], (width, height)) for e in hand])
            except FileNotFoundError as exc:
                skip(str(exc))
                continue
            episode = {"camera_0": cam0, "camera_1": cam1, "observation_state": state, "action": action,
                       "task_id": np.full((n, 1), slot["global_task_id"], dtype=np.int32),
                       "phase_id": np.full((n, 1), k, dtype=np.int32)}
            if "timestamp" in df.columns:
                episode["timestamp"] = df["timestamp"].to_numpy(dtype=np.float32)
            writer.add_episode(episode)
            meta_out["episodes"].append({"task_id": slot["global_task_id"], "episode": stem,
                                         "phase": k, "num_steps": n})
            n_done += 1
        print(f"slot {slot['global_task_id']} ({slot['instruction']!r}): {n_done} episodes", flush=True)

    writer.close()
    (out / "metadata.json").write_text(json.dumps(meta_out, indent=2))
    print(f"wrote {zpath}: {len(meta_out['episodes'])} episodes, "
          f"{len(meta_out['skipped_episodes'])} skipped")


if __name__ == "__main__":
    main()
