"""End-to-end smoke test on synthetic data (needs one CUDA GPU).

For ``rgb`` and ``explicit`` it builds a tiny synthetic replay buffer with
masks, trains a small policy for two steps through ``scripts/train.py``,
reloads the final checkpoint and samples one action chunk with DDIM.

For ``implicit``:

* with ``--grounding_checkpoint`` (the released A2A-GroundingModel.pt; needs the
  A2A-GroundingModel dependencies and about 10 GB of GPU memory), the same
  train / reload / sample cycle runs with the real, strictly loaded grounding
  model as the frozen encoder;
* in every case, a small stand-in grounding encoder with the same
  ``encode_for_policy`` interface checks the affordance-guided pooling
  (region tokens change with the mask, an empty mask gives zero region features)
  and two optimizer steps plus sampling, without the 7 GB checkpoint.

It checks plumbing only; it says nothing about policy quality.

    python tests/smoke_test.py --work_dir /tmp/a2a_policy_smoke \
        [--grounding_checkpoint checkpoints/A2A-GroundingModel.pt]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train  # noqa: E402
from a2a_policy.checkpoint import build_policy, load_policy  # noqa: E402
from a2a_policy.dataset import DEFAULT_MASK_ZARR, AffordanceWindowDataset, collate  # noqa: E402
from a2a_policy.model import region_pool  # noqa: E402


def make_synthetic_zarr(root: Path, n_tasks=2, eps_per_task=3, ep_len=12, hw=(32, 40),
                        state_dim=8, action_dim=7, seed=0) -> None:
    rng = np.random.default_rng(seed)
    H, W = hw
    n = n_tasks * eps_per_task * ep_len
    z = zarr.open(str(root / "replay_buffer.zarr"), mode="w")
    d = z.create_group("data")
    d["camera_0"] = rng.integers(0, 255, (n, H, W, 3), dtype=np.uint8)
    d["camera_1"] = rng.integers(0, 255, (n, H, W, 3), dtype=np.uint8)
    d["observation_state"] = rng.standard_normal((n, state_dim)).astype(np.float32)
    d["action"] = rng.uniform(-1, 1, (n, action_dim)).astype(np.float32)
    d["task_id"] = np.repeat(np.arange(n_tasks), eps_per_task * ep_len)[:, None].astype(np.int64)
    d["phase_id"] = np.zeros((n, 1), dtype=np.int64)
    z.create_group("meta")["episode_ends"] = np.arange(ep_len, n + 1, ep_len, dtype=np.int64)

    masks = np.zeros((n, 2, H, W), dtype=np.uint8)
    masks[:, :, H // 4:H // 2, W // 4:W // 2] = 255
    masks[::5] = 0                                     # some frames without a detection
    m = zarr.open(str(root / DEFAULT_MASK_ZARR), mode="w")
    m["masks"] = masks
    m["scores"] = np.where(masks.reshape(n, 2, -1).max(-1) > 0, 0.9, 0.0).astype(np.float32)

    slots = [{"global_task_id": i, "task_name": f"task_{i}", "phase_id": 0,
              "instruction": f"pick up object {i} and place it in the basket",
              "grounding_prompt": f"object {i}"} for i in range(n_tasks)]
    (root / "metadata.json").write_text(json.dumps({"phase_slots": slots}))


class StandInGrounding(nn.Module):
    """Tiny frozen stand-in for A2A-GroundingModel.encode_for_policy (tests only).

    FPN maps are fixed random projections of the image at 4x / 2x / 1x of the
    R/14 grid, the text features depend on the caption, and every image has
    one instance whose mask is the top-left quadrant with score ``score``.
    """

    def __init__(self, score: float = 0.9):
        super().__init__()
        self.proj = nn.Conv2d(3, 256, 1)
        self.text = nn.Embedding(1000, 256)
        self.score = score

    def encode_for_policy(self, images, captions, text_type=4):
        n, _, r, _ = images.shape
        g = r // 14
        fpn = [self.proj(F.adaptive_avg_pool2d(images, (g * k, g * k))) for k in (4, 2, 1)]
        ids = torch.tensor([[ord(ch) % 1000 for ch in (c + " " * 8)[:8]] for c in captions],
                           device=images.device)
        mask_logits = torch.full((n, 1, 4 * g, 4 * g), -10.0, device=images.device)
        mask_logits[:, :, :2 * g, :2 * g] = 10.0
        return {"backbone_fpn": fpn, "language_features": self.text(ids).transpose(0, 1),
                "language_mask": torch.zeros(n, 8, dtype=torch.bool, device=images.device),
                "scores": torch.full((n, 1), self.score, device=images.device),
                "mask_logits": mask_logits}


def check_region_pool() -> None:
    feat = torch.arange(16.0).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    mask = torch.zeros(1, 8, 8)
    mask[0, :4, :4] = 1                                      # top-left 2x2 cells of the 4x4 grid
    pooled = region_pool(feat, mask)
    assert torch.allclose(pooled, torch.full((1, 2), (0 + 1 + 4 + 5) / 4.0)), pooled
    assert torch.equal(region_pool(feat, torch.zeros(1, 8, 8)), torch.zeros(1, 2))
    print("region_pool ok")


def implicit_with_stand_in(batch: dict, tiny_args: dict) -> None:
    torch.manual_seed(0)
    args = dict(tiny_args, obs_mode="implicit", grounding_resolution=56)
    model = build_policy(args, grounding_encoder=StandInGrounding()).cuda()
    b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert not any(p.requires_grad for p in model.grounding.parameters())
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    model.train()
    assert not model.grounding.training
    for step in range(2):
        loss = model(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        print(f"  stand-in implicit step {step + 1}: loss {float(loss):.4f}")
    model.eval()
    z_mask = model.encode(b)
    model.grounding.score = 0.1                               # below score_threshold -> empty masks
    out = model.ground(b["images"], b["instructions"])
    assert float(out["region_mask"].sum()) == 0.0
    assert not torch.allclose(z_mask, model.encode(b)), "implicit: the region mask has no effect"
    model.grounding.score = 0.9
    chunk = model.predict_action_chunk(b)
    assert chunk.shape == (3, 16, 7) and torch.isfinite(chunk).all() and float(chunk.abs().max()) <= 1.0
    print(f"implicit (stand-in encoder): 2 steps ok, sampled chunk {tuple(chunk.shape)} "
          f"with {model.head.num_inference_steps} DDIM steps")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", default="/tmp/a2a_policy_smoke")
    p.add_argument("--dino_model", default="dinov2_vits14_reg")
    p.add_argument("--grounding_checkpoint", default="",
                   help="released A2A-GroundingModel.pt; enables the real implicit run")
    p.add_argument("--grounding_resolution", type=int, default=336)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this smoke test needs a CUDA GPU")

    work = Path(args.work_dir)
    shutil.rmtree(work, ignore_errors=True)
    data = work / "data"
    data.mkdir(parents=True)
    make_synthetic_zarr(data)

    ds = AffordanceWindowDataset(str(data), split="train", camera0_crop_right_ratio=0.2,
                                 mask_zarr=DEFAULT_MASK_ZARR)
    batch = collate([ds[i] for i in range(3)])
    assert batch["images"].shape == (3, 2, 2, 32, 40, 3), batch["images"].shape
    assert batch["affordance_mask"].shape == (3, 2, 2, 32, 40)
    assert batch["action_chunk_norm"].shape == (3, 16, 7)
    assert float(batch["action_chunk_norm"].abs().max()) <= 1.0 + 1e-5
    print(f"dataset ok: {len(ds)} train windows")
    check_region_pool()

    tiny = ["--dino_model", args.dino_model, "--dino_input_resolution", "56",
            "--d_model", "64", "--n_heads", "4", "--dim_feedforward", "128",
            "--n_encoder_layers", "2", "--head_depth", "2", "--head_width", "64",
            "--state_dim", "8", "--action_dim", "7", "--camera0_crop_right_ratio", "0.0",
            "--per_gpu_batch", "4", "--num_workers", "0", "--epochs", "1", "--max_steps", "2",
            "--warmup_steps", "1", "--log_every", "1", "--val_every_steps", "2",
            "--val_max_batches", "1"]
    tiny_args = vars(train.parse_args(["--zarr", str(data), "--out_dir", str(work / "unused"),
                                       "--obs_mode", "rgb"] + tiny))

    modes = [("rgb", []), ("explicit", [])]
    if args.grounding_checkpoint:
        modes.append(("implicit", ["--grounding_checkpoint", args.grounding_checkpoint,
                                   "--grounding_resolution", str(args.grounding_resolution)]))
    for mode, extra in modes:
        out = work / f"run_{mode}"
        train.main(["--zarr", str(data), "--out_dir", str(out), "--obs_mode", mode] + tiny + extra)
        ckpt = out / "checkpoint_final.pt"
        model, payload = load_policy(str(ckpt), "cuda")
        b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        chunk = model.predict_action_chunk(b)
        assert chunk.shape == (3, 16, 7) and torch.isfinite(chunk).all()
        assert float(chunk.abs().max()) <= 1.0 + 1e-5      # clipped to the normalized range
        if mode == "explicit":                              # the mask must reach the fused embedding
            no_mask = dict(b, affordance_mask=torch.zeros_like(b["affordance_mask"]))
            assert not torch.allclose(model.encode(b), model.encode(no_mask)), f"{mode}: mask has no effect"
        if mode == "implicit":
            g = model.ground(b["images"], b["instructions"])
            print(f"  real A2A-GroundingModel: FPN {[tuple(f.shape[1:]) for f in g['backbone_fpn']]}, "
                  f"top-1 scores {[round(float(s), 3) for s in g['top1_score']]}, "
                  f"mask coverage {float(g['region_mask'].mean()):.3f}")
        print(f"{mode}: trained {payload['step']} steps, checkpoint {ckpt.stat().st_size / 1e6:.1f} MB, "
              f"sampled chunk {tuple(chunk.shape)} with {model.head.num_inference_steps} DDIM steps")
        del model
        torch.cuda.empty_cache()
    if not args.grounding_checkpoint:
        print("implicit with the real A2A-GroundingModel skipped (no --grounding_checkpoint)")
    implicit_with_stand_in(batch, tiny_args)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
