"""A2A-Policy: Transformer-fusion diffusion policy with affordance priors.

Three observation modes share the fusion Transformer and the diffusion head and
differ in the visual encoder and in how the frozen A2A-GroundingModel enters:

* ``rgb`` (DP-RGB baseline): raw RGB frames through a frozen DINOv2; no mask.
* ``explicit`` (A2A-Explicit; UAD-DP with UAD masks): the top-1 mask, computed
  beforehand by the frozen grounding model, is blended into the RGB frame as a
  colored overlay before DINOv2,
      x_out = x * (1 - alpha * m) + color * (alpha * m),
  so frames with an empty mask are passed through unchanged.
* ``implicit`` (A2A-Implicit): the frozen A2A-GroundingModel itself is the
  visual-text encoder. Each frame is run through it with the task instruction
  on the task route (text-conditioned visual prompts active) at
  ``grounding_resolution`` (336 in simulation, 448 on the robot). The
  highest-scoring predicted instance is selected and its mask thresholded;
  each of the three FPN scales is then average-pooled inside that mask
  (affordance-guided pooling in the style of Afford-VLA), giving one
  region token per (frame, camera, scale), projected to ``d_model`` by a
  per-scale linear layer. An empty mask (top-1 score below ``score_threshold``)
  gives a zero region feature. The instruction tokens come from the same
  model's adapted text encoder.

Forward pass (per batch)::

    rgb / explicit:
        images (B, t_obs, n_cams, H, W, 3) uint8 -> resize, ImageNet-normalize
            [explicit: overlay the mask]
            -> frozen DINOv2 patch tokens -> AdaptiveAvgPool(pool_size) -> Linear
            -> image tokens (+ grid / camera / time embeddings)
        instruction -> frozen MiniLM-L6-v2 -> Linear -> language token (1)
    implicit:
        images -> resize to grounding_resolution, normalize (mean = std = 0.5)
            -> frozen A2A-GroundingModel (task route) -> FPN maps + instance scores/masks
            -> top-1 thresholded mask -> masked mean per FPN scale -> Linear per scale
            -> region tokens (+ scale / camera / time embeddings)
        instruction -> the model's text features -> pooled language token (1)
            + projected instruction token sequence
    state history -> Linear + time embedding -> state tokens (t_obs)
    learnable <ACT> token (1)
    Transformer encoder over [<ACT>, state, language, (text), image] -> z = h[<ACT>]
    DiffusionHead(z) -> normalized action chunk (horizon, action_dim)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .head import DiffusionHead

OBS_MODES = ("rgb", "explicit", "implicit")
# Modes that take a per-frame mask from a separate mask model (precomputed for
# training, computed online at test time). Implicit mode computes its own.
MASK_OBS_MODES = ("explicit",)

_MINILM_DIM = 384
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_GROUNDING_MEAN = (0.5, 0.5, 0.5)
_GROUNDING_STD = (0.5, 0.5, 0.5)
_GROUNDING_DIM = 256          # FPN and text-feature width of A2A-GroundingModel
_GROUNDING_SCALES = 3         # FPN scales (4x, 2x, 1x of the ViT patch grid)
_MAX_TEXT_TOKENS = 64
DEFAULT_DINO_MODEL = "dinov2_vitl14_reg"
DEFAULT_TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def load_dinov2(model_type: str = DEFAULT_DINO_MODEL) -> nn.Module:
    """Load a DINOv2 backbone through torch.hub (cached after the first call)."""
    return torch.hub.load("facebookresearch/dinov2", model_type)


def import_a2a_grounding():
    """Import the ``a2a_grounding`` package (A2A-GroundingModel).

    It is looked up on ``sys.path`` first, then in the ``A2A-GroundingModel``
    directory next to ``A2A-Policy`` in this repository. Its own dependency (the
    SAM3-I code base, importable as ``sam3``) must be installed as described in
    ``A2A-GroundingModel/third_party/README.md``.
    """
    try:
        import a2a_grounding  # noqa: F401
    except ImportError:
        sibling = Path(__file__).resolve().parents[2] / "A2A-GroundingModel"
        if (sibling / "a2a_grounding").is_dir() and str(sibling) not in sys.path:
            sys.path.insert(0, str(sibling))
        try:
            import a2a_grounding  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "A2A-GroundingModel is not importable: put A2A-GroundingModel/ on PYTHONPATH and "
                "install its dependencies (A2A-GroundingModel/third_party/README.md)") from exc
    import a2a_grounding
    return a2a_grounding


def load_grounding_model(checkpoint: str, resolution: int = 1008, device: str | torch.device = "cpu"):
    """The released A2A-GroundingModel, loaded strictly (visual prompts included) and frozen."""
    a2a_grounding = import_a2a_grounding()
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"A2A-GroundingModel checkpoint not found: {checkpoint!r}")
    model = a2a_grounding.build_a2a_grounding_model(
        checkpoint_path=checkpoint, device=str(device), eval_mode=True, strict=True,
        resolution=int(resolution), freeze=False)
    for p in model.parameters():
        p.requires_grad = False
    return model.eval()


class MiniLMTextEncoder(nn.Module):
    """Frozen all-MiniLM-L6-v2 sentence embedding (masked mean pool + L2 norm).

    Embeddings are cached per unique instruction string.
    """

    def __init__(self, repo: str = DEFAULT_TEXT_ENCODER) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        self.backbone = AutoModel.from_pretrained(repo)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self._cache: dict[str, Tensor] = {}

    @torch.no_grad()
    def _encode(self, strings: List[str], device: torch.device) -> Tensor:
        enc = self.tokenizer(strings, padding=True, truncation=True,
                             return_tensors="pt").to(device)
        token_emb = self.backbone(**enc).last_hidden_state          # (N, L, 384)
        mask = enc["attention_mask"].unsqueeze(-1).float()          # (N, L, 1)
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return F.normalize(pooled, p=2, dim=1).to(torch.float32)

    def forward(self, instructions: Sequence[str], device: torch.device) -> Tensor:
        instructions = list(instructions)
        missing = [s for s in set(instructions) if s not in self._cache]
        if missing:
            for s, e in zip(missing, self._encode(missing, device)):
                self._cache[s] = e.detach()
        return torch.stack([self._cache[s].to(device) for s in instructions], dim=0)


def masked_mean_text(text_feats: Tensor, text_pad_mask: Tensor) -> Tensor:
    """Mean of (L, N, C) sequence-first text features over non-padding tokens -> (N, C)."""
    tokens = text_feats.transpose(0, 1).float()
    valid = (~text_pad_mask).float().unsqueeze(-1)
    return (tokens * valid).sum(1) / valid.sum(1).clamp_min(1.0)


def top1_region_mask(scores: Tensor, mask_logits: Tensor, score_threshold: float,
                     mask_threshold: float = 0.5) -> tuple[Tensor, Tensor]:
    """Highest-scoring instance per image, binarized; empty if its score < ``score_threshold``.

    scores (N, Q), mask_logits (N, Q, h, w) -> (mask (N, h, w) float in {0, 1}, top-1 score (N,)).
    """
    best = scores.argmax(dim=1)
    idx = torch.arange(scores.shape[0], device=scores.device)
    top_score = scores[idx, best].float()
    mask = (mask_logits[idx, best].float().sigmoid() > mask_threshold).float()
    keep = (top_score >= score_threshold).float().view(-1, 1, 1)
    return mask * keep, top_score


def region_pool(feat: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``feat`` (N, C, h, w) inside ``mask`` (N, H, W); zeros where the mask is empty.

    The mask is reduced to the feature grid by its coverage of each cell, so the
    result equals the average over mask pixels of the (nearest-upsampled) feature map.
    """
    cover = F.adaptive_avg_pool2d(mask.unsqueeze(1).float(), feat.shape[-2:])   # (N, 1, h, w)
    wsum = cover.sum(dim=(2, 3))                                                # (N, 1)
    pooled = (feat.float() * cover).sum(dim=(2, 3)) / wsum.clamp_min(1e-6)
    return torch.where(wsum > 1e-6, pooled, torch.zeros_like(pooled))


class A2APolicy(nn.Module):
    def __init__(
        self,
        obs_mode: str = "rgb",
        action_dim: int = 7,
        horizon: int = 16,
        state_dim: int = 7,
        t_obs: int = 2,
        n_cams: int = 2,
        d_model: int = 1024,
        n_encoder_layers: int = 4,
        n_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        pool_size: int = 4,
        dino_model: str = DEFAULT_DINO_MODEL,
        dino_input_resolution: int = 448,
        freeze_dino: bool = True,
        text_encoder_repo: str = DEFAULT_TEXT_ENCODER,
        grounding_checkpoint: str = "",
        grounding_resolution: int = 336,
        score_threshold: float = 0.7,
        mask_threshold: float = 0.5,
        grounding_encoder: Optional[nn.Module] = None,
        head_depth: int = 6,
        head_width: int = 768,
        num_train_timesteps: int = 100,
        num_inference_steps: int = 8,
        overlay_alpha: float = 0.5,
        overlay_color: Sequence[float] = (1.0, 0.0, 0.0),
        backbone_dtype: torch.dtype = torch.bfloat16,
    ):
        """``grounding_encoder`` replaces the A2A-GroundingModel loaded from
        ``grounding_checkpoint`` (implicit mode; used by the tests). It must
        provide ``encode_for_policy`` with the same outputs."""
        super().__init__()
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}; got {obs_mode!r}")
        if len(overlay_color) != 3:
            raise ValueError(f"overlay_color must be (R, G, B) in [0, 1]; got {overlay_color}")

        self.obs_mode = obs_mode
        self.action_dim = action_dim
        self.horizon = horizon
        self.state_dim = state_dim
        self.t_obs = t_obs
        self.n_cams = n_cams
        self.d_model = d_model
        self.pool_size = pool_size
        self.freeze_dino = freeze_dino
        self.backbone_dtype = backbone_dtype
        self.overlay_alpha = float(overlay_alpha)
        self.score_threshold = float(score_threshold)
        self.mask_threshold = float(mask_threshold)
        self.register_buffer(
            "_overlay_color",
            torch.tensor(tuple(overlay_color), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False)

        self.cam_embed = nn.Embedding(n_cams, d_model)
        self.time_embed = nn.Embedding(t_obs, d_model)
        self.lang_pos = nn.Parameter(torch.zeros(1, 1, d_model))

        if obs_mode == "implicit":
            if grounding_resolution % 14 != 0:
                raise ValueError(f"grounding_resolution must be a multiple of 14, got {grounding_resolution}")
            self.input_resolution = int(grounding_resolution)
            mean, std = _GROUNDING_MEAN, _GROUNDING_STD
            self.grounding = (grounding_encoder if grounding_encoder is not None
                              else load_grounding_model(grounding_checkpoint, grounding_resolution))
            for p in self.grounding.parameters():
                p.requires_grad = False
            self.grounding.eval()
            self.n_scales = _GROUNDING_SCALES
            self.scale_projs = nn.ModuleList(
                [nn.Linear(_GROUNDING_DIM, d_model) for _ in range(self.n_scales)])
            self.scale_embed = nn.Embedding(self.n_scales, d_model)
            self.lang_proj = nn.Linear(_GROUNDING_DIM, d_model)
            self.text_seq_proj = nn.Linear(_GROUNDING_DIM, d_model)
            self.text_pos = nn.Embedding(_MAX_TEXT_TOKENS, d_model)
            self.text_modality_embed = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.text_modality_embed, std=0.02)
        else:
            if dino_input_resolution % 14 != 0:
                raise ValueError(
                    f"dino_input_resolution must be a multiple of 14, got {dino_input_resolution}")
            self.input_resolution = int(dino_input_resolution)
            mean, std = _IMAGENET_MEAN, _IMAGENET_STD
            self.patch_grid = dino_input_resolution // 14
            self.dino = load_dinov2(dino_model)
            self.dino_feat_dim = int(self.dino.embed_dim)
            if freeze_dino:
                self.dino.eval()
                for p in self.dino.parameters():
                    p.requires_grad = False
            self.text_encoder = MiniLMTextEncoder(text_encoder_repo)
            self.text_encoder.eval()
            self.feat_pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
            self.feat_proj = nn.Linear(self.dino_feat_dim, d_model)
            self.grid_embed = nn.Embedding(pool_size * pool_size, d_model)
            self.lang_proj = nn.Linear(_MINILM_DIM, d_model)
        self.register_buffer("_img_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_img_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1),
                             persistent=False)

        self.state_proj = nn.Linear(state_dim, d_model)
        self.state_time_embed = nn.Embedding(t_obs, d_model)
        self.act_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.act_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_encoder_layers)
        self.encoder_norm = nn.LayerNorm(d_model)

        self.head = DiffusionHead(
            action_dim=action_dim, horizon=horizon, cond_dim=d_model, depth=head_depth,
            width=head_width, num_train_timesteps=num_train_timesteps,
            num_inference_steps=num_inference_steps).to(torch.float32)

    # ── bookkeeping ─────────────────────────────────────────────────────────
    @property
    def needs_mask(self) -> bool:
        return self.obs_mode in MASK_OBS_MODES

    def frozen_prefixes(self) -> tuple[str, ...]:
        """State-dict prefixes of frozen modules that are not saved."""
        if self.obs_mode == "implicit":
            return ("grounding.",)
        return ("text_encoder.", "dino.") if self.freeze_dino else ("text_encoder.",)

    def train(self, mode: bool = True):
        """Frozen encoders always stay in eval mode."""
        super().train(mode)
        for name in ("grounding", "text_encoder"):
            if hasattr(self, name):
                getattr(self, name).eval()
        if hasattr(self, "dino") and self.freeze_dino:
            self.dino.eval()
        return self

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ── shared image preprocessing ─────────────────────────────────────────
    def _resize_and_norm(self, images_u8: Tensor) -> Tensor:
        """(B, t, c, H, W, 3) uint8 -> (B*t*c, 3, R, R) normalized for the visual encoder."""
        b, t, c, h, w, ch = images_u8.shape
        assert ch == 3
        # .contiguous() keeps the NCHW memory layout; a channels-last view changes the
        # convolution kernels the encoder runs and hence its bf16 outputs.
        x = images_u8.permute(0, 1, 2, 5, 3, 4).contiguous().reshape(b * t * c, 3, h, w).float() / 255.0
        r = self.input_resolution
        if (h, w) != (r, r):
            x = F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False)
        return (x - self._img_mean) / self._img_std

    def _frame_embeds(self, tokens: Tensor, b: int, t: int, c: int, device) -> Tensor:
        """Add camera / time embeddings to (b*t*c, k, d) tokens -> (b, t*c*k, d)."""
        k = tokens.shape[1]
        tokens = tokens.view(b, t, c, k, self.d_model)
        tokens = tokens + self.cam_embed(torch.arange(c, device=device))[None, None, :, None, :]
        tokens = tokens + self.time_embed(torch.arange(t, device=device))[None, :, None, None, :]
        return tokens.reshape(b, -1, self.d_model)

    # ── rgb / explicit: DINOv2 ──────────────────────────────────────────────
    def _dino_feats(self, x_norm: Tensor) -> Tensor:
        """DINOv2 patch tokens -> (N, D, P, P) float32."""
        grad_ctx = torch.no_grad() if self.freeze_dino else torch.enable_grad()
        with torch.autocast(device_type=x_norm.device.type, dtype=self.backbone_dtype), grad_ctx:
            out = self.dino.forward_features(x_norm)
        tokens = out["x_norm_patchtokens"].to(torch.float32)
        P = self.patch_grid
        return tokens.permute(0, 2, 1).reshape(x_norm.shape[0], self.dino_feat_dim, P, P)

    @torch.no_grad()
    def _overlay(self, x_norm: Tensor, affordance_mask: Tensor) -> Tensor:
        """Blend the binary mask into the (normalized) image as a colored tint."""
        n = x_norm.shape[0]
        m = affordance_mask.to(device=x_norm.device, dtype=torch.float32) / 255.0
        m = m.reshape(n, 1, m.shape[-2], m.shape[-1])
        if m.shape[-2:] != x_norm.shape[-2:]:
            m = F.interpolate(m, size=x_norm.shape[-2:], mode="bilinear", align_corners=False)
        alpha_m = self.overlay_alpha * m.clamp(0.0, 1.0)
        x = x_norm * self._img_std + self._img_mean
        x = x * (1.0 - alpha_m) + self._overlay_color * alpha_m
        return (x - self._img_mean) / self._img_std

    def _dino_tokens(self, images_u8: Tensor, instructions: Sequence[str],
                     affordance_mask: Optional[Tensor]) -> tuple[Tensor, Tensor]:
        b, t, c = images_u8.shape[:3]
        device = images_u8.device
        x_norm = self._resize_and_norm(images_u8)
        if self.obs_mode == "explicit":
            if affordance_mask is None:
                raise RuntimeError("obs_mode='explicit' requires batch['affordance_mask']")
            x_norm = self._overlay(x_norm, affordance_mask)
        feat = self._dino_feats(x_norm)                             # (N, D, P, P)
        tokens = self.feat_proj(self.feat_pool(feat).flatten(2).transpose(1, 2))
        tokens = tokens + self.grid_embed(torch.arange(self.pool_size ** 2, device=device))
        image_tokens = self._frame_embeds(tokens, b, t, c, device)
        lang_emb = self.text_encoder(instructions, device=device)   # (B, 384)
        lang_token = self.lang_proj(lang_emb).unsqueeze(1) + self.lang_pos
        return image_tokens, lang_token

    # ── implicit: A2A-GroundingModel features + affordance-guided pooling ───
    def ground(self, images_u8: Tensor, instructions: Sequence[str]) -> dict:
        """Frozen A2A-GroundingModel on every frame (task route, instruction as the prompt)."""
        b, t, c = images_u8.shape[:3]
        x = self._resize_and_norm(images_u8)
        captions = [ins for ins in instructions for _ in range(t * c)]
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=self.backbone_dtype):
            out = self.grounding.encode_for_policy(x, captions)
        mask, score = top1_region_mask(out["scores"], out["mask_logits"], self.score_threshold,
                                       self.mask_threshold)
        out["region_mask"], out["top1_score"] = mask, score            # (N, h, w), (N,)
        return out

    def _grounding_tokens(self, images_u8: Tensor, instructions: Sequence[str]) -> tuple[Tensor, ...]:
        b, t, c = images_u8.shape[:3]
        device = images_u8.device
        out = self.ground(images_u8, instructions)
        fpn = out["backbone_fpn"]
        if len(fpn) != self.n_scales:
            raise RuntimeError(f"grounding model returned {len(fpn)} FPN levels, expected {self.n_scales}")
        region = []
        for s, fmap in enumerate(fpn):
            pooled = region_pool(fmap, out["region_mask"])          # (N, 256)
            region.append(self.scale_projs[s](pooled) + self.scale_embed.weight[s])
        image_tokens = self._frame_embeds(torch.stack(region, dim=1), b, t, c, device)

        # Instruction features: identical for the t*c frames of a sample, take the first.
        first = torch.arange(b, device=device) * (t * c)
        text_feats = out["language_features"][:, first].float()     # (L, B, 256)
        text_pad = out["language_mask"][first]                      # (B, L), True = padding
        lang_token = self.lang_proj(masked_mean_text(text_feats, text_pad)).unsqueeze(1) + self.lang_pos
        L = min(int(text_feats.shape[0]), _MAX_TEXT_TOKENS)
        text_seq = self.text_seq_proj(text_feats[:L].transpose(0, 1))
        text_seq = text_seq + self.text_pos(torch.arange(L, device=device))[None] + self.text_modality_embed
        return image_tokens, lang_token, text_seq, text_pad[:, :L]

    # ── fusion ──────────────────────────────────────────────────────────────
    def _state_tokens(self, state_history: Tensor) -> Tensor:
        x = self.state_proj(state_history.to(self.state_proj.weight.dtype))
        time_ids = torch.arange(self.t_obs, device=state_history.device)
        return x + self.state_time_embed(time_ids)[None, :, :]

    def encode(self, batch: dict) -> Tensor:
        """Fuse all observation tokens and return the ``<ACT>`` embedding (B, d_model)."""
        instructions = batch["instructions"]
        if not isinstance(instructions, (list, tuple)):
            raise ValueError("batch['instructions'] must be a list of strings")
        images = batch["images"]
        state_tokens = self._state_tokens(batch["state_history"])
        act = self.act_token.expand(images.shape[0], -1, -1)
        if self.obs_mode == "implicit":
            img_tokens, lang_token, text_seq, text_pad = self._grounding_tokens(images, instructions)
            tokens = torch.cat([act, state_tokens, lang_token, text_seq, img_tokens], dim=1)
            pad = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
            start = 1 + state_tokens.shape[1] + 1
            pad[:, start:start + text_seq.shape[1]] = text_pad
            h = self.encoder(tokens, src_key_padding_mask=pad)
        else:
            img_tokens, lang_token = self._dino_tokens(images, instructions, batch.get("affordance_mask"))
            h = self.encoder(torch.cat([act, state_tokens, lang_token, img_tokens], dim=1))
        return self.encoder_norm(h)[:, 0].to(torch.float32)

    # ── train / inference API ───────────────────────────────────────────────
    def forward(self, batch: dict) -> Tensor:
        """Diffusion training loss on ``batch['action_chunk_norm']`` (B, horizon, action_dim)."""
        z = self.encode(batch)
        return self.head(target=batch["action_chunk_norm"].to(torch.float32), z=z)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict, num_inference_steps: Optional[int] = None) -> Tensor:
        """Sample a normalized action chunk (B, horizon, action_dim) with DDIM."""
        return self.head.sample(self.encode(batch), num_inference_steps=num_inference_steps)


__all__ = ["A2APolicy", "OBS_MODES", "MASK_OBS_MODES", "MiniLMTextEncoder", "load_dinov2",
           "load_grounding_model", "import_a2a_grounding", "region_pool", "top1_region_mask"]
