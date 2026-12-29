r"""Precompute per-frame affordance masks (A2A-Explicit and UAD-DP training data).

For every frame and camera, the grounding model (or UAD for the UAD-DP
baseline) is run with the task's query, the top-1 instance is kept if its
score reaches ``--score_threshold`` (grounding model) or the heatmap is
binarized at ``--uad_mask_threshold`` (UAD), and the result is written next to
the replay buffer::

    <zarr>/<out_name>/masks   (N, n_cams, H, W) uint8 in {0, 255}
    <zarr>/<out_name>/scores  (N, n_cams) float32  (0.0 when nothing is kept)

Use the same mask settings for training and for evaluation / deployment; they
are stored as attributes of the output zarr. A2A-Implicit needs no
precomputed masks: it runs A2A-GroundingModel inside the policy.

Example (A2A-GroundingModel):
    python scripts/precompute_masks.py --zarr data/libero_object \
        --source grounding --grounding_checkpoint checkpoints/A2A-GroundingModel.pt
Example (UAD):
    python scripts/precompute_masks.py --zarr data/libero_object \
        --source uad --uad_repo third_party/unsup-affordance \
        --uad_config <uad_config.yaml> --uad_checkpoint <uad_best.pth> \
        --out_name replay_buffer_uad_masks.zarr
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a2a_policy.dataset import DEFAULT_MASK_ZARR, load_task_table  # noqa: E402
from a2a_policy.grounding import add_mask_args, mask_settings, masker_from_args, task_prompts  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True, help="directory with replay_buffer.zarr + metadata.json")
    p.add_argument("--source", choices=["grounding", "uad"], default="grounding")
    p.add_argument("--out_name", default=DEFAULT_MASK_ZARR)
    p.add_argument("--out_dir", default=None,
                   help="where to write <out_name> (default: inside --zarr, where train.py looks for it)")
    p.add_argument("--n_cams", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=16, help="images per forward pass")
    p.add_argument("--chunk_frames", type=int, default=64)
    p.add_argument("--start_frame", type=int, default=0, help="resume from this frame")
    p.add_argument("--max_frames", type=int, default=-1, help="only process this many frames")
    p.add_argument("--device", default="cuda")
    p.add_argument("--log_every", type=int, default=2000)
    add_mask_args(p)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.zarr)
    slots = load_task_table(root / "metadata.json")
    prompts = task_prompts(slots, args.prompt_source)
    for tid, prompt in sorted(prompts.items()):
        print(f"task {tid}: prompt={prompt!r}", flush=True)

    data = zarr.open(str(root / "replay_buffer.zarr"), "r")["data"]
    N, H, W = (int(x) for x in data["camera_0"].shape[:3])
    task_ids = np.asarray(data["task_id"][:, 0], dtype=np.int64)

    out_path = Path(args.out_dir or root) / args.out_name
    out = zarr.open(str(out_path), "a")
    if "masks" not in out:
        comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=2)
        out.create_dataset("masks", shape=(N, args.n_cams, H, W), dtype="uint8", fill_value=0,
                           chunks=(args.chunk_frames, args.n_cams, H, W), compressor=comp)
        out.create_dataset("scores", shape=(N, args.n_cams), dtype="float32", fill_value=0.0,
                           chunks=(args.chunk_frames, args.n_cams), compressor=comp)
        out.attrs.update({"source": args.source, "prompts": {str(k): v for k, v in prompts.items()},
                          **mask_settings(args)})

    masker = masker_from_args(args, args.source, args.device)

    start = args.start_frame
    end = N if args.max_frames <= 0 else min(N, start + args.max_frames)
    frames_per_batch = max(1, args.batch_size // args.n_cams)
    t0, i, next_log = time.time(), start, start + args.log_every
    while i < end:
        j = min(i + frames_per_batch, end)
        cams = [np.asarray(data[f"camera_{c}"][i:j], dtype=np.uint8) for c in range(args.n_cams)]
        images, batch_prompts = [], []
        for k in range(j - i):
            for c in range(args.n_cams):
                images.append(cams[c][k])
                batch_prompts.append(prompts[int(task_ids[i + k])])
        masks, scores = masker(images, batch_prompts)
        out["masks"][i:j] = np.stack(masks).reshape(j - i, args.n_cams, H, W)
        out["scores"][i:j] = np.asarray(scores, dtype=np.float32).reshape(j - i, args.n_cams)
        i = j
        if i >= next_log or i >= end:
            rate = (i - start) / max(time.time() - t0, 1e-6)
            print(f"frames {i}/{end}  {rate:.1f} frames/s", flush=True)
            next_log += args.log_every
    out.attrs["completed_through"] = int(end)
    print(f"wrote {out_path} frames [{start}, {end})")


if __name__ == "__main__":
    main()
