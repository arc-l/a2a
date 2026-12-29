r"""Closed-loop LIBERO evaluation of an A2A-Policy checkpoint.

For explicit checkpoints the affordance mask of every observed frame is
computed online with the same mask source the policy was trained on
(A2A-GroundingModel, or UAD for UAD-DP); pass the same mask options that were
used for ``scripts/precompute_masks.py``. Implicit checkpoints run
A2A-GroundingModel inside the policy with the settings stored in the
checkpoint; ``--grounding_checkpoint`` overrides the stored checkpoint path.

Example:
    MUJOCO_GL=egl python scripts/eval_libero.py \
        --checkpoint runs/explicit/checkpoint_final.pt \
        --zarr_root data/libero_object_train --suite libero_object \
        --episodes 50 --max_steps 400 --replan_every 8 \
        --grounding_checkpoint checkpoints/A2A-GroundingModel.pt \
        --output_json runs/explicit/eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a2a_policy.checkpoint import load_policy  # noqa: E402
from a2a_policy.dataset import load_task_table  # noqa: E402
from a2a_policy.grounding import add_mask_args, masker_from_args, task_prompts  # noqa: E402
from a2a_policy.model import MASK_OBS_MODES  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--zarr_root", required=True,
                   help="training zarr directory (its metadata.json maps tasks to ids and prompts)")
    p.add_argument("--suite", default="libero_object",
                   choices=["libero_object", "libero_spatial", "libero_goal", "libero_10"])
    p.add_argument("--tasks", default="all", help="'all' or comma-separated LIBERO task names")
    p.add_argument("--episodes", type=int, default=25, help="episodes per task")
    p.add_argument("--max_steps", type=int, default=400, help="environment steps per episode")
    p.add_argument("--replan_every", type=int, default=8,
                   help="execute this many actions of each predicted chunk before replanning")
    p.add_argument("--num_inference_steps", type=int, default=None,
                   help="DDIM steps at test time (default: the checkpoint's value, 8)")
    p.add_argument("--cam_resolution", type=int, default=128)
    p.add_argument("--settle_steps", type=int, default=10,
                   help="zero actions applied after reset so objects settle")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_json", required=True)
    p.add_argument("--video_dir", default="", help="if set, save one mp4 per episode (needs ffmpeg)")
    p.add_argument("--video_fps", type=int, default=20)
    add_mask_args(p)
    return p.parse_args(argv)


def save_mp4(frames, path: Path, fps: int) -> bool:
    if not frames:
        return False
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-vf", f"pad={w + w % 2}:{h + h % 2}:0:0:color=black",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
        proc.stdin.close()
        proc.wait(timeout=120)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    # LIBERO init states are pickled; torch>=2.6 defaults torch.load to weights_only=True.
    _torch_load = torch.load

    def _load_full(*a, **kw):
        kw.setdefault("weights_only", False)
        return _torch_load(*a, **kw)

    torch.load = _load_full
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    model, ckpt = load_policy(args.checkpoint, device, num_inference_steps=args.num_inference_steps,
                              grounding_checkpoint=args.grounding_checkpoint or None)
    ta = ckpt["args"]
    t_obs = int(ta["t_obs"])
    scale = np.asarray(ckpt["action_normalizer"]["scale"], dtype=np.float32)
    offset = np.asarray(ckpt["action_normalizer"]["offset"], dtype=np.float32)
    print(f"obs_mode={ta['obs_mode']} t_obs={t_obs} horizon={ta['horizon']} "
          f"ddim_steps={model.head.num_inference_steps}", flush=True)

    slots = load_task_table(Path(args.zarr_root) / "metadata.json")
    name_to_tid = {s["task_name"]: int(s["global_task_id"]) for s in slots}
    prompts = task_prompts(slots, args.prompt_source)
    masker = None
    if ta["obs_mode"] in MASK_OBS_MODES:
        masker = masker_from_args(args, ta["mask_source"], str(device))
        print(f"online masks: source={ta['mask_source']} prompt_source={args.prompt_source}", flush=True)

    suite = benchmark.get_benchmark_dict()[args.suite]()
    wanted = None if args.tasks == "all" else set(args.tasks.split(","))
    task_ids = [i for i in range(suite.n_tasks) if wanted is None or suite.get_task(i).name in wanted]
    if args.video_dir:
        Path(args.video_dir).mkdir(parents=True, exist_ok=True)

    per_task, all_success = {}, []
    for li in task_ids:
        task = suite.get_task(li)
        tid = name_to_tid.get(task.name, li)
        instruction = task.language
        prompt = prompts[tid]
        init_states = suite.get_task_init_states(li)
        env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=args.cam_resolution, camera_widths=args.cam_resolution)
        print(f"\n[{li + 1}/{suite.n_tasks}] {task.name}  prompt={prompt!r}", flush=True)

        successes, lengths = [], []
        for ep in range(args.episodes):
            env.reset()
            obs = env.set_init_state(init_states[ep % len(init_states)])
            for _ in range(args.settle_steps):
                obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32))

            hist = {"front": [], "wrist": [], "state": []}

            def push(o):
                # Images are used exactly as rendered, matching the converted demos.
                grip_open = 1.0 if float(o["robot0_gripper_qpos"][0]) > 0 else 0.0
                state = np.concatenate([np.asarray(o["robot0_joint_pos"], dtype=np.float32).reshape(-1),
                                        [grip_open]]).astype(np.float32)
                for key, val in (("front", np.asarray(o["agentview_image"], dtype=np.uint8)),
                                 ("wrist", np.asarray(o["robot0_eye_in_hand_image"], dtype=np.uint8)),
                                 ("state", state)):
                    hist[key].append(val)
                    del hist[key][:-t_obs]

            for _ in range(t_obs):
                push(obs)

            frames, chunk, k, success = [], None, 0, False
            for step in range(args.max_steps):
                if args.video_dir:
                    frames.append(np.asarray(obs["agentview_image"], dtype=np.uint8))
                if chunk is None or k >= args.replan_every:
                    images = np.stack([np.stack(hist["front"]), np.stack(hist["wrist"])], axis=1)
                    batch = {
                        "images": torch.from_numpy(images[None]).to(device),
                        "state_history": torch.from_numpy(np.stack(hist["state"])[None]).to(device),
                        "instructions": [instruction],
                    }
                    if masker is not None:
                        flat = [img for t in range(t_obs) for img in (hist["front"][t], hist["wrist"][t])]
                        masks, scores = masker(flat, [prompt] * len(flat))
                        batch["affordance_mask"] = torch.from_numpy(
                            np.stack(masks).reshape(1, t_obs, 2, *masks[0].shape)).to(device)
                        batch["affordance_score"] = torch.from_numpy(
                            np.asarray(scores, dtype=np.float32).reshape(1, t_obs, 2)).to(device)
                    chunk = model.predict_action_chunk(batch)[0].cpu().numpy()
                    k = 0
                action = ((chunk[k] - offset) / scale).astype(np.float32)
                obs, _, done, _ = env.step(action)
                k += 1
                push(obs)
                if done:            # LIBERO signals task success with done=True
                    success = True
                    break
            successes.append(success)
            lengths.append(step + 1)
            all_success.append(success)
            print(f"  episode {ep + 1}: steps={step + 1} success={success}", flush=True)
            if args.video_dir:
                tag = "success" if success else "fail"
                save_mp4(frames, Path(args.video_dir) / f"{task.name}_ep{ep + 1:02d}_{tag}.mp4", args.video_fps)
        try:
            env.close()
        except Exception:  # noqa: BLE001  (some LIBERO versions raise on close)
            pass
        per_task[task.name] = {"success_rate": float(np.mean(successes)), "n_success": int(sum(successes)),
                               "n_total": len(successes), "episode_success": successes,
                               "episode_steps": lengths}
        print(f"  {task.name}: {sum(successes)}/{len(successes)}", flush=True)

    summary = {
        "checkpoint": args.checkpoint, "obs_mode": ta["obs_mode"], "suite": args.suite,
        "episodes_per_task": args.episodes, "max_steps": args.max_steps,
        "replan_every": args.replan_every, "num_inference_steps": model.head.num_inference_steps,
        "seed": args.seed, "mask_source": ta.get("mask_source") if masker is not None else None,
        "per_task": per_task,
        "overall_success_rate": float(np.mean(all_success)) if all_success else 0.0,
        "overall_n_success": int(sum(all_success)), "overall_n_total": len(all_success),
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(summary, indent=2))
    print(f"overall {summary['overall_n_success']}/{summary['overall_n_total']}; wrote {args.output_json}")


if __name__ == "__main__":
    main()
