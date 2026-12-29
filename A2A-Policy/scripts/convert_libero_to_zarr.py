r"""Convert LIBERO HDF5 demonstrations into the zarr layout read by A2A-Policy.

Output::

    <out>/replay_buffer.zarr/
        data/camera_0           (N, 128, 128, 3) uint8   agentview
        data/camera_1           (N, 128, 128, 3) uint8   eye-in-hand (wrist)
        data/observation_state  (N, 8) float32           7 joint positions + gripper-open flag
        data/action             (N, 7) float32           LIBERO action (6 end-effector deltas + gripper)
        data/task_id            (N, 1) int64             task slot 0..9
        data/phase_id           (N, 1) int64             always 0
        meta/episode_ends       (E,) int64
    <out>/metadata.json         task slots: instruction and grounding prompt

Images are stored exactly as LIBERO renders them (no flip); the evaluation
script feeds the simulator images the same way.

Example:
    python scripts/convert_libero_to_zarr.py \
        --src /path/to/LIBERO/datasets --suite libero_object --out data/libero_object_train
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import h5py
import numpy as np
import zarr

LIBERO_OBJECT_TASKS = [
    "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
    "pick_up_the_butter_and_place_it_in_the_basket",
    "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
    "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    "pick_up_the_ketchup_and_place_it_in_the_basket",
    "pick_up_the_milk_and_place_it_in_the_basket",
    "pick_up_the_orange_juice_and_place_it_in_the_basket",
    "pick_up_the_salad_dressing_and_place_it_in_the_basket",
    "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
]

LIBERO_SPATIAL_TASKS = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
]

SUITES = {"libero_object": LIBERO_OBJECT_TASKS, "libero_spatial": LIBERO_SPATIAL_TASKS}


def task_to_instruction(task_name: str) -> str:
    return task_name.replace("_", " ")


def task_to_object_prompt(task_name: str) -> str:
    """'pick_up_the_alphabet_soup_and_place_...' -> 'the alphabet soup'."""
    m = re.match(r"pick_up_(the_[^.]+?)_and_place", task_name)
    return (m.group(1) if m else task_name).replace("_", " ")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True,
                   help="LIBERO dataset dir containing <suite>/<task>_demo.hdf5")
    p.add_argument("--suite", default="libero_object", choices=sorted(SUITES))
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--chunk_frames", type=int, default=64)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    src = Path(args.src) / args.suite
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    z_path = out_root / "replay_buffer.zarr"
    if z_path.exists():
        raise FileExistsError(f"output zarr already exists: {z_path}")
    tasks = SUITES[args.suite]

    # Pass 1: frame counts and image size.
    files, total, H, W = [], 0, None, None
    for name in tasks:
        f = src / f"{name}_demo.hdf5"
        if not f.is_file():
            raise FileNotFoundError(f)
        with h5py.File(f, "r") as g:
            demos = list(g["data"].keys())
            n = sum(len(g[f"data/{d}/actions"]) for d in demos)
            if H is None:
                H, W = g[f"data/{demos[0]}/obs/agentview_rgb"].shape[1:3]
        files.append(f)
        total += n
        print(f"{name}: {len(demos)} demos, {n} frames", flush=True)
    print(f"total frames {total}, image {H}x{W}", flush=True)

    # Pass 2: write.
    root = zarr.open(str(z_path), mode="w-")
    data, meta = root.create_group("data"), root.create_group("meta")
    comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=2)
    c = args.chunk_frames

    def array(key, shape, dtype):
        return data.create_dataset(key, shape=(total,) + shape, chunks=(c,) + shape,
                                   dtype=dtype, compressor=comp)

    cams = [array("camera_0", (H, W, 3), "uint8"), array("camera_1", (H, W, 3), "uint8")]
    state_arr = array("observation_state", (8,), "float32")
    action_arr = array("action", (7,), "float32")
    task_arr = array("task_id", (1,), "int64")
    phase_arr = array("phase_id", (1,), "int64")

    t0, ptr, episode_ends = time.time(), 0, []
    for ti, (name, f) in enumerate(zip(tasks, files)):
        with h5py.File(f, "r") as g:
            # HDF5 keys sort as demo_0, demo_1, demo_10, ...; order numerically.
            for d in sorted(g["data"].keys(), key=lambda k: int(k.split("_")[1])):
                demo = g[f"data/{d}"]
                T = len(demo["actions"])
                s, e = ptr, ptr + T
                cams[0][s:e] = np.asarray(demo["obs/agentview_rgb"], dtype=np.uint8)
                cams[1][s:e] = np.asarray(demo["obs/eye_in_hand_rgb"], dtype=np.uint8)
                joints = np.asarray(demo["obs/joint_states"], dtype=np.float32)
                grip_open = (np.asarray(demo["obs/gripper_states"], dtype=np.float32)[:, 0] > 0)
                state_arr[s:e] = np.concatenate([joints, grip_open[:, None].astype(np.float32)], axis=1)
                action_arr[s:e] = np.asarray(demo["actions"], dtype=np.float32)
                task_arr[s:e, 0] = ti
                phase_arr[s:e, 0] = 0
                episode_ends.append(e)
                ptr = e
        print(f"[{ti + 1}/{len(tasks)}] {name} done, {ptr}/{total} frames, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

    ee = np.asarray(episode_ends, dtype=np.int64)
    meta.create_dataset("episode_ends", shape=ee.shape, chunks=ee.shape, dtype="int64",
                        compressor=comp)[:] = ee
    metadata = {
        "num_frames": int(ptr), "num_episodes": len(episode_ends),
        "image_shape_hw": [int(H), int(W)], "cameras": ["agentview", "eye_in_hand"],
        "action_dim": 7, "state_dim": 8, "suite": args.suite, "tasks": tasks,
        "phase_slots": [
            {"global_task_id": ti, "task_name": name, "phase_id": 0,
             "instruction": task_to_instruction(name),
             "grounding_prompt": task_to_object_prompt(name)}
            for ti, name in enumerate(tasks)
        ],
    }
    (out_root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"wrote {z_path} ({ptr} frames, {len(episode_ends)} episodes)")


if __name__ == "__main__":
    main()
