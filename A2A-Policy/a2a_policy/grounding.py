"""Per-frame affordance masks for A2A-Explicit and the UAD-DP baseline.

The same mask provider is used to precompute training masks
(``scripts/precompute_masks.py``) and to compute masks online at evaluation /
deployment time, so the policy sees the same prior in both. (A2A-Implicit does
not use these providers: it runs A2A-GroundingModel inside the policy, see
``model.py``.)

Two sources are supported:

* ``grounding``: the frozen A2A-GroundingModel (``../A2A-GroundingModel``,
  package ``a2a_grounding``), loaded strictly from the released checkpoint
  with its text-conditioned visual prompts, and run on the task route with the
  task instruction as the query.
* ``uad``: the UAD affordance heatmap model (Tang et al.), used for the UAD-DP
  baseline. It is third-party code and is imported from an external clone of
  the ``unsup-affordance`` repository (``uad_repo``), together with a trained
  UAD config and checkpoint.

Both return, per image, a binary uint8 mask in {0, 255} with the image's
height and width, and a float confidence score (0.0 when nothing is kept).
For the grounding model only the highest-scoring instance (top-1) is kept,
and only if its score reaches ``score_threshold``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ImageLike = Union[str, Image.Image, np.ndarray]


def _to_pil(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    return Image.open(image).convert("RGB")


def _add_to_path(path: Optional[str]) -> None:
    if path:
        path = str(Path(path).expanduser().resolve())
        if path not in sys.path:
            sys.path.insert(0, path)


def top1_mask_and_score(pred: dict, out_hw: tuple[int, int],
                        score_threshold: float = 0.0) -> tuple[np.ndarray, float]:
    """Keep the highest-scoring instance.

    ``pred`` holds binary ``masks`` (K, H', W') and ``scores`` (K,). Returns an
    empty mask and score 0.0 if K == 0 or the top-1 score is below
    ``score_threshold``.
    """
    H, W = out_hw
    scores = pred.get("scores")
    if scores is None or len(scores) == 0:
        return np.zeros((H, W), dtype=np.uint8), 0.0
    best = int(np.argmax(scores))
    if float(scores[best]) < score_threshold:
        return np.zeros((H, W), dtype=np.uint8), 0.0
    m = np.asarray(pred["masks"][best]).astype(bool)
    if m.shape != (H, W):
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8))
                       .resize((W, H), Image.NEAREST)) > 127
    return m.astype(np.uint8) * 255, float(scores[best])


class GroundingModelMasker:
    """Batched top-1 masks from the frozen A2A-GroundingModel (task route, 1008x1008 input)."""

    def __init__(self, checkpoint: str, device: str = "cuda", detection_threshold: float = 0.5,
                 score_threshold: float = 0.7, route: str = "task"):
        from .model import import_a2a_grounding, load_grounding_model
        import_a2a_grounding()
        from a2a_grounding.predictor import RESOLUTION, GroundingPredictor
        self.device = torch.device(device)
        self.route = route
        self.score_threshold = float(score_threshold)
        model = load_grounding_model(checkpoint, resolution=RESOLUTION, device=self.device)
        # Instances below detection_threshold are dropped by the post-processing;
        # sigmoid(mask logit) > 0.5 binarizes each instance mask.
        self.predictor = GroundingPredictor(model, threshold=float(detection_threshold),
                                            device=str(self.device), resolution=RESOLUTION)

    def predict(self, images: Sequence[ImageLike], prompts: Sequence[str]) -> List[dict]:
        """All kept instances per image: {"masks": (K, H, W) bool, "scores": (K,) float32}."""
        return self.predictor.predict([_to_pil(im) for im in images], list(prompts), route=self.route)

    def __call__(self, images: Sequence[np.ndarray],
                 prompts: Sequence[str]) -> tuple[List[np.ndarray], List[float]]:
        """Top-1 binary masks (uint8 {0, 255}) and scores for HxWx3 uint8 frames."""
        out = [top1_mask_and_score(p, im.shape[:2], self.score_threshold)
               for p, im in zip(self.predict(images, prompts), images)]
        return [m for m, _ in out], [s for _, s in out]


class UADMasker:
    """Binarized UAD heatmaps (UAD-DP baseline).

    Pipeline: resize to 448x448 and ImageNet-normalize, frozen DINOv2-ViT-S/14
    (registers) patch tokens (32x32x384), MiniLM text embedding of the prompt,
    UAD ``Conv2DFiLMNet`` heatmap, bilinear resize to the frame size, threshold.
    """

    def __init__(self, uad_repo: str, uad_config: str, uad_checkpoint: str,
                 device: str = "cuda", mask_threshold: float = 0.1,
                 text_encoder_repo: str = "sentence-transformers/all-MiniLM-L6-v2"):
        import yaml
        repo = Path(uad_repo).expanduser()
        _add_to_path(str(repo / "src") if (repo / "src").is_dir() else str(repo))
        from model.network import Conv2DFiLMNet  # UAD repository

        from .model import MiniLMTextEncoder, load_dinov2
        self.device = torch.device(device)
        self.mask_threshold = float(mask_threshold)
        self.dino = load_dinov2("dinov2_vits14_reg").to(self.device).eval()
        self.text = MiniLMTextEncoder(text_encoder_repo).to(self.device).eval()
        with open(uad_config) as f:
            cfg = yaml.safe_load(f)
        net = Conv2DFiLMNet(**cfg["model"])
        net.build()
        ckpt = torch.load(uad_checkpoint, map_location="cpu", weights_only=False)
        net.load_state_dict(ckpt["model"], strict=True)
        self.net = net.to(self.device).eval()
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: Sequence[np.ndarray],
                 prompts: Sequence[str]) -> tuple[List[np.ndarray], List[float]]:
        masks, scores = [], []
        for im, prompt in zip(images, prompts):
            H, W = im.shape[:2]
            x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float()
            x = x.unsqueeze(0).to(self.device) / 255.0
            x = F.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                feat = self.dino.forward_features(x)
            tok = feat["x_norm_patchtokens"].to(torch.float32).permute(0, 2, 1).reshape(1, 384, 32, 32)
            heat = torch.sigmoid(self.net(tok, self.text([prompt], self.device)))
            heat = F.interpolate(heat, size=(H, W), mode="bilinear", align_corners=False)
            masks.append((heat > self.mask_threshold).to(torch.uint8).squeeze().cpu().numpy() * 255)
            scores.append(float(heat.max()))
        return masks, scores


def build_masker(source: str, *, device: str = "cuda", grounding_checkpoint: str = "",
                 detection_threshold: float = 0.5, score_threshold: float = 0.7,
                 uad_mask_threshold: float = 0.1,
                 uad_repo: str = "", uad_config: str = "", uad_checkpoint: str = ""):
    """Construct a mask provider. ``source`` is ``grounding`` or ``uad``."""
    if source == "grounding":
        if not grounding_checkpoint or not os.path.isfile(grounding_checkpoint):
            raise FileNotFoundError(f"grounding checkpoint not found: {grounding_checkpoint!r}")
        return GroundingModelMasker(grounding_checkpoint, device, detection_threshold, score_threshold)
    if source == "uad":
        for name, value in (("uad_repo", uad_repo), ("uad_config", uad_config),
                            ("uad_checkpoint", uad_checkpoint)):
            if not value:
                raise ValueError(f"mask source 'uad' needs --{name}")
        return UADMasker(uad_repo, uad_config, uad_checkpoint, device, uad_mask_threshold)
    raise ValueError(f"unknown mask source {source!r}")


def add_grounding_checkpoint_arg(p) -> None:
    p.add_argument("--grounding_checkpoint", default="",
                   help="A2A-GroundingModel checkpoint (A2A-GroundingModel.pt)")


def add_mask_args(p, prompt_source: bool = True, grounding_checkpoint: bool = True) -> None:
    """Mask-provider options shared by precompute, evaluation and deployment."""
    g = p.add_argument_group("affordance masks (explicit mode)")
    if grounding_checkpoint:
        add_grounding_checkpoint_arg(g)
    g.add_argument("--detection_threshold", type=float, default=0.5,
                   help="A2A-GroundingModel instance detection threshold")
    g.add_argument("--score_threshold", type=float, default=0.7,
                   help="keep the top-1 grounding instance only if its score is at least this "
                        "(otherwise the mask is empty and the frame is left unchanged)")
    if prompt_source:
        g.add_argument("--prompt_source", choices=["instruction", "grounding_prompt"],
                       default="instruction",
                       help="grounding query per task: the full task instruction, or the metadata "
                            "'grounding_prompt' (an object phrase)")
    g.add_argument("--uad_repo", default="", help="clone of the unsup-affordance (UAD) repository")
    g.add_argument("--uad_config", default="", help="UAD model config (.yaml)")
    g.add_argument("--uad_checkpoint", default="", help="UAD checkpoint (.pth)")
    g.add_argument("--uad_mask_threshold", type=float, default=0.1,
                   help="binarization threshold of the UAD heatmap")


def mask_settings(args) -> dict:
    return {k: getattr(args, k) for k in (
        "detection_threshold", "score_threshold", "uad_mask_threshold", "prompt_source")
        if hasattr(args, k)}


def task_prompts(slots: Sequence[dict], prompt_source: str) -> dict[int, str]:
    """Grounding query per task id (``prompt_source``: instruction | grounding_prompt)."""
    out = {}
    for s in slots:
        if prompt_source == "instruction":
            out[int(s["global_task_id"])] = s["instruction"]
        else:
            out[int(s["global_task_id"])] = s.get("grounding_prompt") or s["instruction"]
    return out


def masker_from_args(args, source: str, device: str = "cuda"):
    """Build the mask provider described by :func:`add_mask_args` options."""
    return build_masker(
        source, device=device, grounding_checkpoint=args.grounding_checkpoint,
        detection_threshold=args.detection_threshold, score_threshold=args.score_threshold,
        uad_mask_threshold=args.uad_mask_threshold, uad_repo=args.uad_repo,
        uad_config=args.uad_config, uad_checkpoint=args.uad_checkpoint)


__all__ = ["GroundingModelMasker", "UADMasker", "build_masker", "top1_mask_and_score",
           "add_mask_args", "add_grounding_checkpoint_arg", "mask_settings", "masker_from_args",
           "task_prompts"]
