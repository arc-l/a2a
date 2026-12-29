"""Diffusion action head in the style of Diffusion Policy (Chi et al.).

The head denoises a normalized action chunk ``(horizon, action_dim)`` with
values in [-1, 1], conditioned on the policy's ``<ACT>`` embedding ``z``.

* Noise schedule: DDPM with ``num_train_timesteps`` (default 100) steps and the
  squared-cosine beta schedule; the network predicts the added noise (epsilon).
* Sampling: DDIM with ``num_inference_steps`` (default 8) steps over the same
  schedule, clipping the predicted clean chunk to [-1, 1] at every step.
* Denoiser: a Transformer decoder over the ``horizon`` action tokens
  (``depth`` layers, width ``width``), following Diffusion Policy's
  transformer denoiser: the action tokens use causal self-attention and
  cross-attend to two condition tokens, the diffusion-timestep embedding and
  the projected ``z``.

The schedulers come from the ``diffusers`` package (pip dependency).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_schedulers(num_train_timesteps: int):
    from diffusers import DDIMScheduler, DDPMScheduler
    common = dict(num_train_timesteps=int(num_train_timesteps), beta_start=0.0001, beta_end=0.02,
                  beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon")
    return (DDPMScheduler(variance_type="fixed_small", **common),
            DDIMScheduler(set_alpha_to_one=True, steps_offset=0, **common))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32)
                          * (-math.log(10000.0) / (half - 1)))
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class TransformerDenoiser(nn.Module):
    """epsilon_theta(x_t, t, z) for an action chunk ``x_t`` of shape (B, horizon, action_dim)."""

    def __init__(self, action_dim: int, horizon: int, cond_dim: int, depth: int = 6, width: int = 768,
                 n_heads: Optional[int] = None, dropout: float = 0.1, causal_attn: bool = True):
        super().__init__()
        n_heads = n_heads or max(1, width // 64)
        self.horizon = horizon
        self.input_emb = nn.Linear(action_dim, width)
        self.pos_emb = nn.Parameter(torch.zeros(1, horizon, width))
        self.drop = nn.Dropout(dropout)
        self.time_emb = SinusoidalPosEmb(width)
        self.cond_obs_emb = nn.Linear(cond_dim, width)
        self.cond_pos_emb = nn.Parameter(torch.zeros(1, 2, width))       # [timestep, z]
        self.cond_encoder = nn.Sequential(nn.Linear(width, 4 * width), nn.Mish(), nn.Linear(4 * width, width))
        layer = nn.TransformerDecoderLayer(d_model=width, nhead=n_heads, dim_feedforward=4 * width,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth)
        self.ln_f = nn.LayerNorm(width)
        self.out = nn.Linear(width, action_dim)
        if causal_attn:
            mask = torch.triu(torch.full((horizon, horizon), float("-inf")), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)
        else:
            self.causal_mask = None
        self.apply(self._init_weights)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.cond_pos_emb, std=0.02)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            nn.init.normal_(m.in_proj_weight, std=0.02)
            nn.init.zeros_(m.in_proj_bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        h = self.drop(self.input_emb(x) + self.pos_emb)
        cond = torch.stack([self.time_emb(t.to(x.device)), self.cond_obs_emb(z)], dim=1)
        cond = self.cond_encoder(self.drop(cond + self.cond_pos_emb))
        h = self.decoder(tgt=h, memory=cond, tgt_mask=self.causal_mask)
        return self.out(self.ln_f(h))


class DiffusionHead(nn.Module):
    """Conditional DDPM/DDIM head over a normalized action chunk.

    Args:
        action_dim, horizon: shape of the action chunk.
        cond_dim: width of the conditioning vector (the policy's ``d_model``).
        depth, width: Transformer denoiser depth and width.
        num_train_timesteps: DDPM steps used for training (and the DDIM grid).
        num_inference_steps: DDIM steps used by :meth:`sample`.
    """

    def __init__(self, action_dim: int, horizon: int, cond_dim: int, depth: int = 6, width: int = 768,
                 num_train_timesteps: int = 100, num_inference_steps: int = 8, dropout: float = 0.1):
        super().__init__()
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.net = TransformerDenoiser(action_dim, horizon, cond_dim, depth=depth, width=width, dropout=dropout)
        self.noise_scheduler, self.inference_scheduler = _make_schedulers(self.num_train_timesteps)

    def set_num_inference_steps(self, num_inference_steps: int) -> None:
        self.num_inference_steps = int(num_inference_steps)

    def forward(self, target: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Epsilon-prediction MSE for ``target`` (B, horizon, action_dim) given ``z`` (B, cond_dim)."""
        noise = torch.randn_like(target)
        t = torch.randint(0, self.num_train_timesteps, (target.shape[0],), device=target.device)
        noisy = self.noise_scheduler.add_noise(target, noise, t)
        return F.mse_loss(self.net(noisy, t, z), noise)

    @torch.no_grad()
    def sample(self, z: torch.Tensor, num_inference_steps: Optional[int] = None,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """DDIM sampling (eta = 0); returns (B, horizon, action_dim) in [-1, 1]."""
        sched = self.inference_scheduler
        sched.set_timesteps(int(num_inference_steps or self.num_inference_steps))
        x = torch.randn(z.shape[0], self.horizon, self.action_dim, device=z.device, dtype=z.dtype,
                        generator=generator)
        for t in sched.timesteps:
            eps = self.net(x, t.to(z.device), z)
            x = sched.step(eps, t, x).prev_sample
        return x.clamp(-1.0, 1.0)


__all__ = ["DiffusionHead", "TransformerDenoiser"]
