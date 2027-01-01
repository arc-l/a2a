"""A2A-GroundingModel, built from components of the SAM3-I code base.

SAM3-I (pinned commit, see ``third_party/README.md``) is installed as the
``sam3`` package. This file adds what A2A-GroundingModel needs on top of it:

1. ``local_affordance_prompt``: text-conditioned visual prompts injected into the
   later blocks of the frozen ViT trunk (``visual_prompt.py``).  Because the
   prompts depend on the instruction, image features are computed per route
   after the text has been encoded.  Prompts are applied on the task route only
   (``text_type`` 3 or 4); the oracle route runs the trunk without them.
2. Pixel-decoder adapters (``segmentation_head.pixel_decoder.adapter{1,12,2}``),
   using SAM3-I's ``PixelDecoder(adapter_config=...)``, with the route
   (``text_type``) passed through to the pixel decoder.
3. A model builder that matches the released checkpoint layout exactly, so
   the released weights load with ``strict=True``, optionally at an input
   resolution other than 1008 (used by A2A-Policy at 336 / 448).
4. ``encode_for_policy``: a tensor-level forward pass that returns the
   multi-scale FPN features, the instruction features and the instance
   predictions of a batch of frames (used by A2A-Implicit).

``A2ASegmentationHead`` and the trunk and grounding forward passes override methods of
SAM3 / SAM3-I and are adapted from their code (Copyright (c) Meta Platforms, Inc. and
affiliates; SAM License, https://github.com/facebookresearch/sam3/blob/main/LICENSE).

Everything else (O-/bridge/T-adapters in the text encoder, fusion encoder,
decoder and mask predictor, the stage logic, losses and trainer) is SAM3-I code
used unchanged.

Route convention (SAM3-I ``text_type``):
    1 = no adapter (plain SAM3), 2 = oracle route (ORPS, O-adapter),
    4 = task route (TRPS, bridge adapter followed by T-adapter;
        3 is the same route with the bridge adapter detached, identical at inference).
Deployment uses only the task route.
"""

import contextlib
import copy
import logging
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

import sam3.model_builder as mb
from sam3.model.data_misc import FindStage
from sam3.model.geometry_encoders import Prompt
from sam3.model.maskformer_segmentation import PixelDecoder, UniversalSegmentationHead
from sam3.model.model_misc import MultiheadAttentionWrapper, SAM3Output
from sam3.model.sam3_image import Sam3Image
from sam3.model.vitdet import get_abs_pos

from .visual_prompt import TextConditionedVisualPrompt

logger = logging.getLogger(__name__)

ADAPTER_CONFIG = {"adapter_dim": 64, "adapter_heads": 4, "adapter_scale": 1.0}
ORACLE_TEXT_TYPE = 2
TASK_TEXT_TYPE = 4
# Routes on which the visual prompts are applied. The policy code that ran
# against the original model notes that the prompt path fires only for
# text_type 3 or 4, i.e. the task route.
PROMPT_TEXT_TYPES = (3, 4)
# SAM3-I's freeze whitelist plus the visual-prompt module.
TRAINABLE_KEYWORDS = mb.TRAINABLE_KEYWORDS + ("local_affordance_prompt",)


# ---------------------------------------------------------------------------
# Segmentation head: pass the route to the pixel-decoder adapters
# ---------------------------------------------------------------------------
class A2ASegmentationHead(UniversalSegmentationHead):
    """SAM3-I's UniversalSegmentationHead with ``text_type`` forwarded to the pixel decoder.

    The route is passed explicitly (not stored on the module) so activation
    checkpointing recomputes each route with its own adapters.
    """

    def _embed_pixels_routed(self, backbone_feats, image_ids, encoder_hidden_states, text_type):
        feature_device = backbone_feats[0].device
        model_device = self.device
        image_ids_ = image_ids.to(feature_device)
        assert self.use_encoder_inputs
        if backbone_feats[0].shape[0] > 1:
            backbone_visual_feats = [feat[image_ids_, ...].to(model_device) for feat in backbone_feats]
        else:
            backbone_visual_feats = [bb_feat.clone() for bb_feat in backbone_feats]
        encoder_hidden_states = encoder_hidden_states.permute(1, 2, 0)
        spatial_dim = math.prod(backbone_feats[-1].shape[-2:])
        encoder_visual_embed = encoder_hidden_states[..., :spatial_dim].reshape(-1, *backbone_feats[-1].shape[1:])
        backbone_visual_feats[-1] = encoder_visual_embed
        if self.act_ckpt and self.training:
            return checkpoint.checkpoint(self.pixel_decoder, backbone_visual_feats, text_type, use_reentrant=False)
        return self.pixel_decoder(backbone_visual_feats, text_type)

    def forward(
        self,
        backbone_feats: List[torch.Tensor],
        obj_queries: torch.Tensor,
        image_ids,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        prompt: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
        text_type=1,
        **kwargs,
    ) -> Dict[str, Optional[torch.Tensor]]:
        assert encoder_hidden_states is not None
        assert self.presence_head is None and not self.no_dec and not self.aux_masks
        if self.cross_attend_prompt is not None:
            tgt2 = self.cross_attn_norm(encoder_hidden_states)
            tgt2 = self.cross_attend_prompt(query=tgt2, key=prompt, value=prompt, key_padding_mask=prompt_mask)[0]
            encoder_hidden_states = tgt2 + encoder_hidden_states

        pixel_embed = self._embed_pixels_routed(backbone_feats, image_ids, encoder_hidden_states, text_type)
        instance_embeds = self.instance_seg_head(pixel_embed)
        if text_type == 1:
            predictor = self.mask_predictor
        elif text_type == 2:
            predictor = self.mask_predictor_adapter1
        elif text_type in (3, 4):
            predictor = self.mask_predictor_adapter2
        else:
            raise ValueError(f"Unsupported text_type {text_type}")
        return {
            "pred_masks": predictor(obj_queries[-1], instance_embeds),
            "semantic_seg": self.semantic_seg_head(pixel_embed),
            "presence_logit": None,
        }


def _create_segmentation_head(adapter_config: dict) -> A2ASegmentationHead:
    # Same arguments as sam3.model_builder._create_segmentation_head, plus pixel-decoder adapters.
    pixel_decoder = PixelDecoder(
        num_upsampling_stages=3, interpolation_mode="nearest", hidden_dim=mb.D_MODEL,
        compile_mode=None, adapter_config=adapter_config,
    )
    cross_attend_prompt = MultiheadAttentionWrapper(num_heads=mb.N_HEADS, dropout=0, embed_dim=mb.D_MODEL)
    return A2ASegmentationHead(
        hidden_dim=mb.D_MODEL, upsampling_stages=3, aux_masks=False, presence_head=False,
        dot_product_scorer=None, act_ckpt=True, cross_attend_prompt=cross_attend_prompt,
        pixel_decoder=pixel_decoder,
    )


# ---------------------------------------------------------------------------
# Image model
# ---------------------------------------------------------------------------
class A2AGroundingModel(Sam3Image):
    """A2A-GroundingModel: SAM3 with instruction adapters and text-conditioned visual prompts.

    ``forward(batch, inst_stage, is_two)`` keeps SAM3-I's training interface:
      * ``"1_1"``: oracle route only (ORPS queries, ``simple_query``)
      * ``"1_2"``: task route only (TRPS queries, ``complex_query``)
      * ``"3"``:   both routes; returns ``[out_a, out_b]`` for the KL / disagreement losses
    """

    def __init__(self, *args, visual_prompt: Optional[TextConditionedVisualPrompt] = None,
                 prompt_inject: str = "post", **kwargs):
        super().__init__(*args, **kwargs)
        assert prompt_inject in ("pre", "post")
        self.prompt_inject = prompt_inject
        self.use_visual_prompt = visual_prompt is not None
        if visual_prompt is not None:
            self.local_affordance_prompt = visual_prompt
        self.has_adapter = True

    # ---- vision trunk with prompts -------------------------------------------------
    def _trunk(self):
        return self.backbone.vision_backbone.trunk

    def _first_prompt_layer(self) -> int:
        trunk = self._trunk()
        if not self.use_visual_prompt:
            return len(trunk.blocks)
        return min(self.local_affordance_prompt.prompt_layers)

    def _run_block(self, idx: int, x: torch.Tensor, add: Optional[torch.Tensor]) -> torch.Tensor:
        trunk = self._trunk()
        blk = trunk.blocks[idx]
        if add is not None and self.prompt_inject == "pre":
            x = x + add.to(x.dtype)
        if trunk.use_act_checkpoint and self.training:
            x = checkpoint.checkpoint(blk, x, use_reentrant=False)
        else:
            x = blk(x)
        if add is not None and self.prompt_inject == "post":
            x = x + add.to(x.dtype)
        return x

    def trunk_prefix(self, images: torch.Tensor) -> torch.Tensor:
        """Instruction-independent part of the ViT trunk (blocks before the first prompt layer)."""
        trunk = self._trunk()
        assert not trunk.retain_cls_token and not trunk.return_interm_layers
        x = trunk.patch_embed(images)
        h, w = x.shape[1], x.shape[2]
        if trunk.pos_embed is not None:
            x = x + get_abs_pos(trunk.pos_embed, trunk.pretrain_use_cls_token, (h, w),
                                trunk.retain_cls_token, tiling=trunk.tile_abs_pos)
        x = trunk.ln_pre(x)
        for i in range(self._first_prompt_layer()):
            x = self._run_block(i, x, None)
        return x

    def trunk_suffix(self, x: torch.Tensor, seed: Optional[torch.Tensor]) -> List[torch.Tensor]:
        trunk = self._trunk()
        vp = self.local_affordance_prompt if self.use_visual_prompt else None
        layers = set(vp.prompt_layers) if vp is not None else set()
        for i in range(self._first_prompt_layer(), len(trunk.blocks)):
            add = vp.layer_prompt(seed, i) if (vp is not None and seed is not None and i in layers) else None
            x = self._run_block(i, x, add)
        x = trunk.ln_post(x)
        return [x.permute(0, 3, 1, 2)]

    def image_features(self, prefix: torch.Tensor, seed: Optional[torch.Tensor]) -> Dict:
        """Neck + VL-backbone output dict, as ``SAM3VLBackbone.forward_image`` returns it."""
        neck = self.backbone.vision_backbone
        x = self.trunk_suffix(prefix, seed)[-1]
        sam3_out, sam3_pos = [], []
        for conv in neck.convs:
            y = conv(x)
            sam3_out.append(y)
            sam3_pos.append(neck.position_encoding(y).to(y.dtype))
        assert neck.sam2_convs is None, "instance interactivity is not supported"
        scalp = self.backbone.scalp
        if scalp > 0:
            sam3_out, sam3_pos = sam3_out[:-scalp], sam3_pos[:-scalp]
        return {
            "vision_features": sam3_out[-1],
            "vision_pos_enc": sam3_pos,
            "backbone_fpn": sam3_out,
            "sam2_backbone_out": None,
        }

    # ---- routes ---------------------------------------------------------------------
    @staticmethod
    def _sample_captions(find_text_batch, key: str) -> List[str]:
        return [random.choice(x[key]) for x in find_text_batch]

    def forward(self, input, inst_stage=None, is_two=False):
        stage = inst_stage if inst_stage is not None else self.inst_stage
        texts = input.find_text_batch
        if stage == "1_1":
            routes = [("simple_query", ORACLE_TEXT_TYPE)]
        elif stage == "1_2":
            routes = [("complex_query", TASK_TEXT_TYPE)]
        elif stage == "3":
            routes = [("simple_query", ORACLE_TEXT_TYPE), ("complex_query", TASK_TEXT_TYPE)]
            if is_two:
                routes = routes[::-1]
        else:
            raise ValueError(f"A2A-GroundingModel supports inst_stage 1_1, 1_2 and 3, got {stage!r}")
        return self.forward_routes(input, [(self._sample_captions(texts, k), tt, k) for k, tt in routes])

    def forward_routes(self, input, routes: Sequence[Tuple[List[str], int, str]]):
        """Run one or more (captions, text_type, name) routes on a collated SAM3 batch."""
        assert len(input.find_inputs) == 1
        device = self.device
        find_input = input.find_inputs[0]
        find_target = input.find_targets[0]
        img_ids = find_input.img_ids

        # One image-feature map per query (prompts depend on the query text).
        q_images = input.img_batch[img_ids]
        per_query_input = copy.copy(find_input)
        per_query_input.img_ids = torch.arange(len(img_ids), device=img_ids.device)

        frozen_prefix = not any(p.requires_grad for p in self._trunk().parameters())
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen_prefix):
            unique_ids, inverse = torch.unique(img_ids, return_inverse=True)
            prefix = self.trunk_prefix(input.img_batch[unique_ids])[inverse]

        outputs = []
        for captions, text_type, name in routes:
            text_out = self.backbone.forward_text(captions=captions, text_type=text_type, device=device)
            seed = None
            if self.use_visual_prompt and text_type in PROMPT_TEXT_TYPES:
                seed = self.local_affordance_prompt.seed(
                    q_images,
                    text_out["language_features"][:, find_input.text_ids],
                    text_out["language_mask"][find_input.text_ids],
                )
            backbone_out = {"img_batch_all_stages": q_images}
            backbone_out.update(self.image_features(prefix, seed))
            backbone_out.update(text_out)
            geometric_prompt = Prompt(
                box_embeddings=find_input.input_boxes,
                box_mask=find_input.input_boxes_mask,
                box_labels=find_input.input_boxes_label,
            )
            out = self.forward_grounding(
                backbone_out=backbone_out, find_input=per_query_input, find_target=find_target,
                geometric_prompt=geometric_prompt.clone(), text_type=text_type,
            )
            out["query_type"] = name
            stage_out = SAM3Output(iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE)
            stage_out.append([out])
            outputs.append(stage_out)
        return outputs if len(outputs) > 1 else outputs[0]

    # ---- tensor-level interface (A2A-Policy) ------------------------------------------
    @staticmethod
    def _plain_find_stage(n: int, device) -> FindStage:
        """One text query per image and no geometric prompts (as SAM3-I's collator builds it)."""
        ids = torch.arange(n, device=device, dtype=torch.long)
        return FindStage(
            img_ids=ids, text_ids=ids,
            input_boxes=torch.zeros(0, n, 4, device=device),
            input_boxes_mask=torch.ones(n, 0, dtype=torch.bool, device=device),
            input_boxes_label=torch.zeros(0, n, dtype=torch.long, device=device),
            input_points=torch.zeros(n, 0, 257, device=device),
            input_points_mask=torch.ones(n, 0, dtype=torch.bool, device=device),
            object_ids=[[] for _ in range(n)],
        )

    def encode_for_policy(self, images: torch.Tensor, captions: Sequence[str],
                          text_type: int = TASK_TEXT_TYPE) -> Dict[str, torch.Tensor]:
        """Run one route on a batch of preprocessed frames.

        Args:
            images: (N, 3, R, R), resized to the model resolution and normalized
                with mean = std = 0.5 (SAM3 preprocessing).
            captions: N instructions, one per image.
            text_type: route (default: the task route).

        Returns a dict with
            ``backbone_fpn``: list of multi-scale FPN maps (N, 256, h_s, w_s), finest first;
            ``language_features`` (L, N, 256) and ``language_mask`` (N, L, True = padding);
            ``scores`` (N, Q): instance scores, sigmoid(logit) * sigmoid(presence),
                as SAM3-I's ``PostProcessImage`` computes them;
            ``mask_logits`` (N, Q, h_m, w_m): instance mask logits.
        """
        n = images.shape[0]
        assert len(captions) == n
        device = images.device
        text_out = self.backbone.forward_text(captions=list(captions), text_type=text_type, device=device)
        prefix = self.trunk_prefix(images)
        seed = None
        if self.use_visual_prompt and text_type in PROMPT_TEXT_TYPES:
            seed = self.local_affordance_prompt.seed(images, text_out["language_features"],
                                                     text_out["language_mask"])
        feats = self.image_features(prefix, seed)
        backbone_out = {"img_batch_all_stages": images}
        backbone_out.update(feats)
        backbone_out.update(text_out)
        find_input = self._plain_find_stage(n, device)
        geometric_prompt = Prompt(box_embeddings=find_input.input_boxes, box_mask=find_input.input_boxes_mask,
                                  box_labels=find_input.input_boxes_label)
        out = self.forward_grounding(backbone_out=backbone_out, find_input=find_input, find_target=None,
                                     geometric_prompt=geometric_prompt, text_type=text_type)
        scores = out["pred_logits"].sigmoid().squeeze(-1)
        if out.get("presence_logit_dec") is not None:
            scores = scores * out["presence_logit_dec"].sigmoid().view(n, 1)
        return {
            "backbone_fpn": list(feats["backbone_fpn"]),
            "language_features": text_out["language_features"],
            "language_mask": text_out["language_mask"],
            "scores": scores,
            "mask_logits": out["pred_masks"],
        }


# ---------------------------------------------------------------------------
# Builder / loading
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _model_resolution(resolution: int):
    """Temporarily set SAM3-I's module-level input resolution while modules are created.

    The ViT RoPE grid, position encodings and feature sizes are derived from
    ``sam3.model_builder.RESOLUTION`` at construction time.
    """
    resolution = int(resolution)
    if resolution % 14 != 0:
        raise ValueError(f"resolution must be a multiple of 14 (ViT patch size), got {resolution}")
    saved = mb.RESOLUTION
    mb.RESOLUTION = resolution
    try:
        yield
    finally:
        mb.RESOLUTION = saved


# Buffers that are a fixed function of the input grid, not learned: the RoPE tables of the
# ViT's global-attention blocks. They are saved in checkpoints at the training resolution.
_RESOLUTION_BUFFERS = ("attn.freqs_cis",)


def _drop_resolution_buffers(model: nn.Module, state: dict) -> Tuple[dict, set]:
    """Drop grid-dependent buffers whose shape differs from the model's (other input resolution).

    The model keeps the tables it computed for its own resolution. Every other
    tensor is still loaded strictly.
    """
    own = model.state_dict()
    drop = [k for k, v in state.items()
            if k.endswith(_RESOLUTION_BUFFERS) and k in own and own[k].shape != v.shape]
    return {k: v for k, v in state.items() if k not in drop}, set(drop)


def freeze_non_trainable(model: nn.Module) -> Tuple[int, int]:
    """Freeze everything except adapters and visual prompts (SAM3 backbone stays frozen)."""
    frozen = trainable = 0
    for name, param in model.named_parameters():
        train = any(kw in name for kw in TRAINABLE_KEYWORDS)
        param.requires_grad_(train)
        trainable += int(train)
        frozen += int(not train)
    return frozen, trainable


def _load_state(path: str) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        return ckpt["model"]
    return ckpt


def _init_from_sam3(model: nn.Module, sam3_checkpoint: str):
    """Initialise from base SAM3 weights (``facebook/sam3`` ``sam3.pt``), as SAM3-I does for stage 1-1.

    Adapters start as identity (zero output projections), the three mask
    predictors start from SAM3's mask predictor, and the visual-prompt scales
    start at zero, so the initial model equals frozen SAM3.
    """
    raw = _load_state(sam3_checkpoint)
    remapped = mb._remap_detector_tracker_keys(raw, has_tracker=False) if any(k.startswith("detector.") for k in raw) else raw
    model_state = model.state_dict()
    filtered = mb._filter_matching_weights(remapped, model_state)
    missing, _ = model.load_state_dict(filtered, strict=False)
    critical = [k for k in missing if "adapter" not in k and "local_affordance_prompt" not in k
                and not k.startswith("backbone.text.")]
    if critical:
        logger.warning("SAM3 init: %d non-adapter weights missing, e.g. %s", len(critical), critical[:5])
    # The legacy backbone.text copy mirrors the language backbone.
    model.backbone.text.load_state_dict(model.backbone.language_backbone.state_dict())
    mb._sync_segmentation_head_adapters(model, from_mask_predictor=True)
    mb._zero_init_adapters(model)
    print(f"Initialised from SAM3: {len(filtered)} tensors loaded, {len(missing)} left at init")


def _migrate_oracle_to_task_route(model: nn.Module, state: dict):
    """SAM3-I's stage 1-1 -> 1-2 initialisation: bridge <- O-adapter, T-adapter <- 0, seg-head T <- O."""
    mb._sync_segmentation_head_adapters(model, from_adapter1=True, from_mask_predictor=False)
    mb._copy_adapter1_to_adapter12(model, state)
    mb._zero_adapter2_non_seg(model)


def build_a2a_grounding_model(
    checkpoint_path: Optional[str] = None,
    sam3_checkpoint: Optional[str] = None,
    bpe_path: Optional[str] = None,
    device: str = "cuda",
    eval_mode: bool = True,
    inst_stage: str = "3",
    strict: bool = True,
    migrate_oracle_to_task: bool = False,
    use_visual_prompt: bool = True,
    prompt_layers: Optional[Sequence[int]] = tuple(range(21, 32)),
    prompt_inject: str = "post",
    visual_act: str = "gelu",
    layer_act: str = "gelu",
    adapter_config: Optional[dict] = None,
    freeze: bool = True,
    resolution: int = 1008,
    **unused,
) -> "A2AGroundingModel":
    """Build A2A-GroundingModel.

    checkpoint_path: an A2A-GroundingModel checkpoint (e.g. the released
        ``A2A-GroundingModel.pt``, or a checkpoint written by ``scripts/train.py``).
        Loaded with ``strict`` (default True).
    sam3_checkpoint: base SAM3 ``sam3.pt``; used only when ``checkpoint_path`` is None
        (training from scratch, stage 1-1).
    migrate_oracle_to_task: apply SAM3-I's stage 1-1 -> 1-2 initialisation after
        loading ``checkpoint_path`` (use when starting stage 1-2 from a stage 1-1 checkpoint).
    use_visual_prompt / prompt_inject / visual_act / layer_act: the visual-prompt
        forward pass is a reconstruction (see a2a_grounding/visual_prompt.py). The
        checkpoint fixes the parameter shapes and which ViT blocks receive prompts
        (21-31), but not whether the prompt is added before ("pre") or after
        ("post") each block, nor the activation functions.
    resolution: square input size the model is built for (multiple of 14). The
        released model was trained at 1008; A2A-Policy runs it at 336 (simulation)
        or 448 (robot). No learned weight depends on it; only the RoPE tables of the
        four global-attention ViT blocks (``*.attn.freqs_cis``, fixed functions of the
        patch grid) are recomputed for the new grid instead of being loaded. All
        other tensors are still loaded with ``strict``.
    """
    if unused:
        logger.info("Ignoring unused builder arguments: %s", sorted(unused))
    adapter_config = dict(adapter_config or ADAPTER_CONFIG)
    bpe_path = bpe_path or mb._default_bpe_path()

    with _model_resolution(resolution):
        vision = mb._create_vision_backbone(compile_mode=None, enable_inst_interactivity=False)
        text = mb._create_text_encoder(bpe_path, inst_stage, adapter_config)
        backbone = mb._create_vl_backbone(vision, text)
        transformer = mb._create_sam3_transformer(adapter_config=adapter_config)
        dot_prod_scoring = mb._create_dot_product_scoring()
        segmentation_head = _create_segmentation_head(adapter_config)
        geometry_encoder = mb._create_geometry_encoder()

    from sam3.train.matcher import BinaryHungarianMatcherV2
    matcher = BinaryHungarianMatcherV2(focal=True, cost_class=2.0, cost_bbox=5.0, cost_giou=2.0,
                                       alpha=0.25, gamma=2, stable=False)
    visual_prompt = None
    if use_visual_prompt:
        visual_prompt = TextConditionedVisualPrompt(prompt_layers=prompt_layers, visual_act=visual_act,
                                                    layer_act=layer_act)
    model = A2AGroundingModel(
        backbone=backbone, transformer=transformer, input_geometry_encoder=geometry_encoder,
        segmentation_head=segmentation_head, num_feature_levels=1, o2m_mask_predict=True,
        dot_prod_scoring=dot_prod_scoring, use_instance_query=False, multimask_output=True,
        inst_interactive_predictor=None, inst_stage=inst_stage, matcher=matcher,
        share_mlp_params=True, use_margin_loss=False, use_infonce_loss=False,
        visual_prompt=visual_prompt, prompt_inject=prompt_inject,
    )
    # SAM3-I's loader attaches a second (unused) text-encoder copy as ``backbone.text``;
    # it is part of the released checkpoint layout, so keep it for strict loading.
    model.backbone.text = mb._create_text_encoder(bpe_path, "1_1", adapter_config)

    if checkpoint_path is not None:
        state = _load_state(checkpoint_path)
        if not use_visual_prompt:
            state = {k: v for k, v in state.items() if not k.startswith("local_affordance_prompt.")}
        state, recomputed = _drop_resolution_buffers(model, state)
        result = model.load_state_dict(state, strict=False)
        if recomputed:
            print(f"resolution {resolution}: {len(recomputed)} RoPE tables recomputed for the new grid")
        if strict:
            missing = [k for k in result.missing_keys if k not in recomputed]
            if missing or result.unexpected_keys:
                raise RuntimeError(f"strict loading of {checkpoint_path} failed: missing={missing[:8]} "
                                   f"unexpected={result.unexpected_keys[:8]}")
        if not strict:
            print(f"Loaded {checkpoint_path}: missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}")
        if migrate_oracle_to_task:
            _migrate_oracle_to_task_route(model, state)
        del state
    elif sam3_checkpoint is not None:
        _init_from_sam3(model, sam3_checkpoint)
    else:
        logger.warning("No weights loaded: model is randomly initialised")

    if freeze:
        frozen, trainable = freeze_non_trainable(model)
        print(f"Freeze: {frozen} parameter tensors frozen, {trainable} trainable")
    if device == "cuda":
        model = model.cuda()
    elif device:
        model = model.to(device)
    if eval_mode:
        model.eval()
    return model
