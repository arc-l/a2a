"""Text-conditioned visual prompts for A2A-GroundingModel.

The module turns an instruction and the raw image into additive prompts for the
later blocks of the frozen SAM3 ViT trunk (paper, "Text-conditioned visual
prompts"):

    z      = masked mean of the language tokens T (padding excluded)
    b      = W_b LN(z)                     (task_proj)
    g      = sigmoid(W_g LN(z))            (task_gate)
    V      = visual_proj(patch_proj(I))    (patch projection + shallow conv net)
    alpha  = softmax_j(V_j . b / sqrt(d_p)) over spatial locations j
    S_j    = LN(V_j * (1 + alpha_j g) + b) (prompt_norm)
    P^(l)  = shared_mlp(layer_mlps[l](S))  (layer-specific projection to ViT width)
    X^(l) <- X^(l) + gamma_l P^(l)         (gamma_l = layer_scales[l], zero-initialised)

Parameter names and shapes match the released checkpoint
(``local_affordance_prompt.*``).  The released ``layer_scales`` are non-zero only
for blocks 21-31, so prompts are injected into those blocks by default.

Reconstruction note: the original source of this module was not available when
this release was prepared.  Tensor names and shapes are fixed by the checkpoint
and the equations above follow the paper; parameter-free details (activation
functions, where inside the trunk the prompt is added) are documented choices,
exposed as constructor arguments.
"""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _act(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name in ("identity", "none"):
        return nn.Identity()
    raise ValueError(f"Unknown activation {name!r}")


class TextConditionedVisualPrompt(nn.Module):
    def __init__(
        self,
        text_dim: int = 256,
        prompt_dim: int = 64,
        vit_dim: int = 1024,
        num_layers: int = 32,
        patch_size: int = 14,
        prompt_layers: Optional[Sequence[int]] = tuple(range(21, 32)),
        visual_act: str = "gelu",
        layer_act: str = "gelu",
    ):
        super().__init__()
        self.prompt_dim = prompt_dim
        self.num_layers = num_layers
        self.prompt_layers = tuple(sorted(prompt_layers)) if prompt_layers is not None else tuple(range(num_layers))

        # gamma_l, one per ViT block, zero-initialised so training starts from the frozen model.
        self.layer_scales = nn.Parameter(torch.zeros(num_layers))
        # Patch projection on the (normalised) input image: one token per ViT patch.
        self.patch_proj = nn.Conv2d(3, prompt_dim, kernel_size=patch_size, stride=patch_size)
        # Shallow visual network.
        self.visual_proj = nn.Sequential(
            nn.Conv2d(prompt_dim, prompt_dim, kernel_size=3, padding=1),
            _act(visual_act),
            nn.Conv2d(prompt_dim, prompt_dim, kernel_size=1),
        )
        # Text bias b and channel gate g from the pooled instruction vector.
        self.task_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, prompt_dim))
        self.task_gate = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, prompt_dim))
        self.prompt_norm = nn.LayerNorm(prompt_dim)
        # Layer-specific projections followed by a shared projection to the ViT width.
        self.shared_mlp = nn.Linear(prompt_dim, vit_dim)
        self.layer_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(prompt_dim, prompt_dim), _act(layer_act)) for _ in range(num_layers)]
        )

    @staticmethod
    def pool_text(text_feats: torch.Tensor, text_pad_mask: torch.Tensor) -> torch.Tensor:
        """Masked mean of language tokens.

        text_feats: (L, B, C) sequence-first, as returned by SAM3's text encoder.
        text_pad_mask: (B, L), True at padding positions (SAM3 convention).
        """
        tokens = text_feats.transpose(0, 1)  # (B, L, C)
        valid = (~text_pad_mask).to(tokens.dtype).unsqueeze(-1)
        return (tokens * valid).sum(1) / valid.sum(1).clamp(min=1.0)

    def seed(self, images: torch.Tensor, text_feats: torch.Tensor, text_pad_mask: torch.Tensor) -> torch.Tensor:
        """Return the prompt seed S with shape (B, h, w, d_p)."""
        v = self.visual_proj(self.patch_proj(images))  # (B, d_p, h, w)
        bsz, dim, h, w = v.shape
        v = v.flatten(2).transpose(1, 2)  # (B, HW, d_p)

        z = self.pool_text(text_feats, text_pad_mask).to(v.dtype)  # (B, C)
        b = self.task_proj(z)  # (B, d_p)
        g = torch.sigmoid(self.task_gate(z))  # (B, d_p)

        logits = torch.einsum("bnc,bc->bn", v, b) / math.sqrt(dim)
        alpha = F.softmax(logits.float(), dim=1).to(v.dtype)  # normalised over spatial locations

        s = v * (1.0 + alpha.unsqueeze(-1) * g.unsqueeze(1)) + b.unsqueeze(1)
        s = self.prompt_norm(s)
        return s.view(bsz, h, w, dim)

    def layer_prompt(self, seed: torch.Tensor, layer: int) -> torch.Tensor:
        """gamma_l * P^(l), shape (B, h, w, vit_dim)."""
        return self.layer_scales[layer] * self.shared_mlp(self.layer_mlps[layer](seed))
