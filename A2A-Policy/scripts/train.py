r"""Train A2A-Policy (A2A-Explicit, A2A-Implicit) or the DP-RGB / UAD-DP baselines.

Single GPU:
    python scripts/train.py --zarr data/libero_object --out_dir runs/explicit \
        --obs_mode explicit ...

Multi-GPU (DDP):
    torchrun --nproc_per_node 4 scripts/train.py ...

``--obs_mode explicit`` reads a mask zarr produced by
``scripts/precompute_masks.py`` (``--mask_zarr``); UAD-DP is ``--obs_mode
explicit`` trained on UAD masks (``--mask_source uad``). ``--obs_mode implicit``
runs the frozen A2A-GroundingModel (``--grounding_checkpoint``) online on every
training frame and needs no precomputed masks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a2a_policy.checkpoint import build_policy, load_trainable_state, save_checkpoint  # noqa: E402
from a2a_policy.dataset import DEFAULT_MASK_ZARR, AffordanceWindowDataset, collate  # noqa: E402
from a2a_policy.model import MASK_OBS_MODES, OBS_MODES  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True, help="directory containing replay_buffer.zarr and metadata.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--obs_mode", choices=OBS_MODES, required=True,
                   help="rgb = DP-RGB; explicit = mask overlay (A2A-Explicit / UAD-DP); "
                        "implicit = A2A-GroundingModel features pooled in the top-1 mask (A2A-Implicit)")
    p.add_argument("--mask_zarr", default=DEFAULT_MASK_ZARR,
                   help="mask zarr (absolute, or relative to --zarr); used by explicit")
    p.add_argument("--mask_source", choices=["grounding", "uad"], default="grounding",
                   help="which model produced --mask_zarr; recorded so evaluation and "
                        "deployment compute the same masks online")
    p.add_argument("--overlay_alpha", type=float, default=0.5,
                   help="overlay opacity: x_out = x*(1-a*m) + color*(a*m)")
    p.add_argument("--overlay_color", default="1.0,0.0,0.0", help="overlay R,G,B in [0, 1]")

    # A2A-Implicit: frozen A2A-GroundingModel as the visual-text encoder
    p.add_argument("--grounding_checkpoint", default="",
                   help="A2A-GroundingModel checkpoint (implicit; recorded for evaluation)")
    p.add_argument("--grounding_resolution", type=int, default=336,
                   help="input size of the grounding model in implicit mode (336 sim, 448 robot)")
    p.add_argument("--score_threshold", type=float, default=0.7,
                   help="implicit: the top-1 instance mask is used only if its score is at least this")
    p.add_argument("--mask_threshold", type=float, default=0.5,
                   help="implicit: binarization threshold of the top-1 instance mask probability")

    # data
    p.add_argument("--t_obs", type=int, default=2)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--state_dim", type=int, default=7)
    p.add_argument("--action_dim", type=int, default=7)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--camera0_crop_right_ratio", type=float, default=0.2,
                   help="crop this fraction off the right of camera_0 (then resize back)")

    # vision backbone (rgb / explicit)
    p.add_argument("--dino_model", default="dinov2_vitl14_reg", help="torch.hub DINOv2 variant (frozen)")
    p.add_argument("--dino_input_resolution", type=int, default=448, help="multiple of 14")
    p.add_argument("--freeze_dino", type=int, default=1)

    # fusion transformer
    p.add_argument("--d_model", type=int, default=1024)
    p.add_argument("--n_encoder_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--dim_feedforward", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pool_size", type=int, default=4, help="rgb / explicit: image tokens per camera = pool_size^2")

    # diffusion head
    p.add_argument("--head_depth", type=int, default=6, help="Transformer denoiser layers")
    p.add_argument("--head_width", type=int, default=768, help="Transformer denoiser width")
    p.add_argument("--num_train_timesteps", type=int, default=100, help="DDPM noise-schedule steps")
    p.add_argument("--num_inference_steps", type=int, default=8,
                   help="DDIM sampling steps (validation, and the default at test time)")

    # optimization
    p.add_argument("--per_gpu_batch", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max_steps", type=int, default=-1, help="if > 0, stop after this many steps")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--grad_clip", type=float, default=3.0)

    # logging / checkpoints
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_every_steps", type=int, default=500)
    p.add_argument("--save_every_steps", type=int, default=2000)
    p.add_argument("--max_keep_ckpts", type=int, default=8)
    p.add_argument("--val_max_batches", type=int, default=50)
    p.add_argument("--resume", default="", help="checkpoint to resume from")
    return p.parse_args(argv)


def init_dist():
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def cosine_lr(step: int, warmup: int, total: int, base_lr: float) -> float:
    """Linear warmup, then cosine decay to 0 at ``total``."""
    if step < warmup:
        return base_lr * step / max(1, warmup)
    if total <= warmup:
        return base_lr
    progress = min((step - warmup) / max(1, total - warmup), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def all_reduce_mean(value: float, world_size: int, device) -> float:
    if world_size <= 1 or not dist.is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return float(t.item())


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, normalizer: dict, max_batches: int) -> dict:
    """Validation diffusion loss and action MSE (normalized and in raw units)."""
    model.eval()
    raw = model.module if isinstance(model, DDP) else model
    scale = torch.as_tensor(normalizer["scale"], dtype=torch.float32, device=device)
    offset = torch.as_tensor(normalizer["offset"], dtype=torch.float32, device=device)
    losses, mse_norm, mse_raw = [], [], []
    for i, batch in enumerate(loader):
        if 0 < max_batches <= i:
            break
        batch = to_device(batch, device)
        losses.append(float(model(batch)))
        pred = raw.predict_action_chunk(batch)
        target = batch["action_chunk_norm"].to(pred.dtype)
        mse_norm.append(float((pred - target).pow(2).mean()))
        mse_raw.append(float((((pred - offset) / scale) - ((target - offset) / scale)).pow(2).mean()))
    model.train()
    mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
    return {"val_loss": mean(losses), "val_mse_norm": mean(mse_norm), "val_mse_raw": mean(mse_raw)}


def rotate_checkpoints(out_dir: Path, max_keep: int) -> None:
    if max_keep <= 0:
        return
    ckpts = sorted(out_dir.glob("checkpoint_step*.pt"), key=lambda p: p.stat().st_mtime)
    for old in ckpts[:-max_keep]:
        old.unlink(missing_ok=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    rank, local_rank, world_size, device = init_dist()
    is_main = rank == 0

    def log(msg: str) -> None:
        if is_main:
            print(msg, flush=True)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # ── data ────────────────────────────────────────────────────────────────
    mask_zarr = args.mask_zarr if args.obs_mode in MASK_OBS_MODES else None
    ds_kwargs = dict(zarr_root=args.zarr, t_obs=args.t_obs, horizon=args.horizon,
                     val_ratio=args.val_ratio, seed=args.seed,
                     camera0_crop_right_ratio=args.camera0_crop_right_ratio, mask_zarr=mask_zarr)
    train_ds = AffordanceWindowDataset(split="train", **ds_kwargs)
    val_ds = AffordanceWindowDataset(split="val", **ds_kwargs)
    log(f"obs_mode={args.obs_mode}  train windows={len(train_ds)}  val windows={len(val_ds)}")

    distributed = world_size > 1
    train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=args.per_gpu_batch, shuffle=train_sampler is None,
        sampler=train_sampler, num_workers=args.num_workers, collate_fn=collate,
        pin_memory=True, persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None, drop_last=True)
    val_loader = DataLoader(
        val_ds, batch_size=args.per_gpu_batch, shuffle=False, sampler=val_sampler,
        num_workers=max(1, args.num_workers // 2), collate_fn=collate, pin_memory=True)

    # ── model / optimizer ───────────────────────────────────────────────────
    if args.obs_mode == "implicit" and not args.grounding_checkpoint:
        raise SystemExit("--obs_mode implicit needs --grounding_checkpoint")
    model = build_policy(vars(args)).to(device)
    log(f"params: total {model.total_param_count() / 1e6:.1f}M  "
        f"trainable {model.trainable_param_count() / 1e6:.1f}M")
    raw_model = model
    if distributed:
        # Frozen encoders (DINOv2 / MiniLM / A2A-GroundingModel) are not synchronized by DDP.
        frozen = [k for k in model.state_dict() if k.startswith(model.frozen_prefixes())]
        DDP._set_params_and_buffers_to_ignore_for_model(model, frozen)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    step, start_epoch = 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_trainable_state(raw_model, ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step, start_epoch = int(ckpt.get("step", 0)), int(ckpt.get("epoch", 0))
        log(f"resumed from {args.resume} at step {step}")

    out_dir = Path(args.out_dir)
    normalizer = train_ds.get_action_normalizer_state()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out_dir / "action_normalizer.json").write_text(
            json.dumps({k: v.tolist() for k, v in normalizer.items()}, indent=2))

    def save(tag: str, epoch: int, best: float) -> Path:
        return save_checkpoint(out_dir / f"checkpoint_{tag}.pt", raw_model, optimizer, normalizer,
                               vars(args), step, epoch,
                               extra={"scheduler_state": {"step": step, "best_val_mse_norm": best}})

    # ── train loop ──────────────────────────────────────────────────────────
    log(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} start_step={step}")
    model.train()
    best_val = float("inf")
    t0 = time.time()
    done = False
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch_losses = []
        for batch in train_loader:
            batch = to_device(batch, device)
            for g in optimizer.param_groups:
                g["lr"] = cosine_lr(step, args.warmup_steps, total_steps, args.lr)
            loss = model(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
            step += 1

            if step % args.log_every == 0:
                log(f"[step {step}/{total_steps}] epoch {epoch} loss {float(loss):.4f} "
                    f"lr {optimizer.param_groups[0]['lr']:.2e} grad {float(grad_norm):.2f} "
                    f"elapsed {(time.time() - t0) / 60:.1f}min")

            if step % args.val_every_steps == 0:
                metrics = evaluate(model, val_loader, device, normalizer, args.val_max_batches)
                metrics = {k: all_reduce_mean(v, world_size, device) for k, v in metrics.items()}
                log(f"[val @ step {step}] " + " ".join(f"{k}={v:.5f}" for k, v in metrics.items()))
                if is_main and metrics["val_mse_norm"] < best_val:
                    best_val = metrics["val_mse_norm"]
                    log(f"  saved {save('best_val', epoch + 1, best_val)}")

            if is_main and step % args.save_every_steps == 0:
                log(f"saved {save(f'step{step:07d}', epoch + 1, best_val)}")
                rotate_checkpoints(out_dir, args.max_keep_ckpts)

            if args.max_steps > 0 and step >= args.max_steps:
                done = True
                break
        log(f"[epoch {epoch}] mean train loss {np.mean(epoch_losses) if epoch_losses else float('nan'):.4f}")
        if done:
            break

    if is_main:
        log(f"saved {save('final', args.epochs, best_val)}")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
