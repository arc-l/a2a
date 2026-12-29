#!/usr/bin/env python3
"""
infer_mag.py — Multi-Instance Affordance Generation (MAG).

MAG extends single-instance generation (SAG, ``inference/infer_affordgen.py``)
to cluttered multi-object scenes. For a scene image I and an ORPS prompt P
("handle of the mug"):

  1. SAM3 text prompting supplies candidate part masks (m_i, s_i), and
     Grounding DINO supplies object boxes for the object named in P.
  2. Every instance is routed through one of three branches:
       (i)   direct accept      s_i >= tau     keep the SAM3 mask as-is;
       (ii)  SAG-refine         s_i <  tau     use m_i as the SAG seed inside its
                                               matched Grounding DINO crop, with
                                               pixels outside (m_i dilated by K)
                                               filled with neutral gray;
       (iii) SAG-from-scratch   unmatched box  run SAG from an empty mask in each
                                               Grounding DINO box that no SAM3
                                               mask was matched to.
  3. Refined crop masks are mapped back to scene coordinates and kept as
     separate instance masks; their union is the multi-region annotation.

The click policy is the same SAG policy (no retraining). SAG itself is imported
from ``inference/infer_affordgen.py`` and is not re-implemented here.

The default ``--routing paper`` follows Alg. 1 of the paper. ``--routing
sam3_first`` is a faster alternative (see the README): Grounding DINO is queried
only when SAM3 returns no candidate, low-score seeds are refined in the tight
box of the seed mask, and there is no box matching.

Outputs (under --out_dir):
    records.jsonl                               one record per (image, prompt)
    run_config.json                             resolved settings of this run
    <image_stem>/<prompt_slug>/instance_XX.png  binary instance masks (scene size)
    <image_stem>/<prompt_slug>/merged.png       union of the instance masks
    <image_stem>/<prompt_slug>/overlay.png      visual check (one colour per instance)

All masks are machine-generated proposals. They are meant for human review
before they are used as training or evaluation labels.

Usage:
    python mag/infer_mag.py \
        --ckpt   runs/affordgen_lora/checkpoint-XXXX \
        --sam3   models/sam3/sam3.pt \
        --image  scene.jpg \
        --prompt "drawer of the nightstand" --prompt "handle of the nightstand" \
        --out_dir runs/mag_demo --gpu 0
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# Reuse the released SAG inference code (VLM + SAM3 loaders and the click loop).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from infer_affordgen import build_sam3, build_vlm, run_affordgen  # noqa: E402

BRANCH_DIRECT = "direct_accept"
BRANCH_REFINE = "sag_refine"
BRANCH_SCRATCH = "sag_from_scratch"
BRANCH_WHOLE = "whole_image_fallback"

GRAY = {"gray": 128, "white": 255, "black": 0}


# ── prompt helpers ────────────────────────────────────────────────────────────
_OF_THE = re.compile(r"^(?P<part>.+?)\s+of\s+the\s+(?P<obj>.+?)\s*$", re.IGNORECASE)


def split_prompt(prompt: str):
    """'handle of the mug' -> ('handle', 'mug'). The object name is what the
    detector is asked for; prompts without 'X of the Y' use the whole prompt."""
    m = _OF_THE.match(prompt.strip())
    if not m:
        return None, prompt.strip()
    obj = m.group("obj").strip().replace("_", " ").replace("/", " or ")
    return m.group("part").strip(), obj


def safe_name(s: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s[:max_len] or "unnamed"


# ── geometry helpers ──────────────────────────────────────────────────────────
def mask_to_tight_bbox(mask: np.ndarray):
    """Tight [x1, y1, x2, y2] (exclusive max) of a bool mask, or None."""
    ys = np.where(np.any(mask, axis=1))[0]
    xs = np.where(np.any(mask, axis=0))[0]
    if len(ys) == 0 or len(xs) == 0:
        return None
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]


def filter_oversized_boxes(boxes_and_scores, image_size, max_area_ratio: float):
    """Drop boxes covering more than max_area_ratio of the image (whole-scene
    catch-all detections swallow every instance and confuse SAG)."""
    W, H = image_size
    img_area = max(1, W * H)
    kept = []
    for box, score in boxes_and_scores:
        x1, y1, x2, y2 = box
        if max(0, x2 - x1) * max(0, y2 - y1) / img_area <= max_area_ratio:
            kept.append((box, score))
    return kept


def crop_with_margin(image: Image.Image, box_xyxy, margin: float = 0.0):
    """Crop around box_xyxy with a relative margin. Returns (crop, (x_off, y_off))."""
    W, H = image.size
    x1, y1, x2, y2 = box_xyxy
    pad_x, pad_y = int((x2 - x1) * margin), int((y2 - y1) * margin)
    cx1 = max(0, int(x1) - pad_x); cy1 = max(0, int(y1) - pad_y)
    cx2 = min(W, int(x2) + pad_x); cy2 = min(H, int(y2) + pad_y)
    return image.crop((cx1, cy1, cx2, cy2)), (cx1, cy1)


def crop_mask(mask: np.ndarray, offset, crop_size):
    """Slice a scene-size mask down to a crop window (C_i)."""
    cx, cy = offset
    w, h = crop_size
    H, W = mask.shape
    sub = mask[max(0, cy):min(H, cy + h), max(0, cx):min(W, cx + w)]
    out = np.zeros((h, w), dtype=bool)
    out[: sub.shape[0], : sub.shape[1]] = sub
    return out


def paste_mask_back(crop_mask_arr: np.ndarray, offset, full_size):
    """Inverse crop mapping C_i^{-1}: crop-space mask -> scene-size mask."""
    W, H = full_size
    full = np.zeros((H, W), dtype=bool)
    cx, cy = offset
    h_c, w_c = crop_mask_arr.shape
    full[cy:cy + h_c, cx:cx + w_c] = crop_mask_arr[: H - cy, : W - cx]
    return full


def dilate(mask: np.ndarray, kernel_size: int, iterations: int) -> np.ndarray:
    """m ⊕ K with an elliptical kernel; kernel_size <= 1 returns the mask."""
    if kernel_size <= 1 or iterations <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask.astype(np.uint8) * 255, kernel, iterations=iterations) > 0


def gray_mask_out(crop: Image.Image, keep: np.ndarray, fill: str) -> Image.Image:
    """Fill every crop pixel outside `keep` with a constant colour, so that
    neighbouring objects cannot attract the SAG clicks."""
    arr = np.array(crop.convert("RGB")).astype(np.uint8)
    arr[~keep] = GRAY.get(fill, 128)
    return Image.fromarray(arr)


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def box_containment(inner, outer) -> float:
    """Fraction of box `inner` that lies inside box `outer`."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ix * iy / area


def match_candidates_to_boxes(cand_boxes, det_boxes, metric: str, thresh: float):
    """For each SAM3 candidate, return the index of its matched detector box or
    None. A part box is small relative to its object box, so the default metric
    is containment of the part box in the object box; ties go to the box with
    the higher IoU (the tighter object). Several parts may share one box."""
    matches = []
    for cb in cand_boxes:
        best, best_key = None, None
        for j, db in enumerate(det_boxes):
            iou = box_iou(cb, db)
            score = box_containment(cb, db) if metric == "containment" else iou
            if score < thresh:
                continue
            key = (score, iou)
            if best_key is None or key > best_key:
                best, best_key = j, key
        matches.append(best)
    return matches


# ── SAM3 text prompting (candidate masks m_i, scores s_i) ─────────────────────
def sam3_text_candidates(image: Image.Image, prompt: str, sam3_processor,
                         score_thresh: float, max_area_ratio: float):
    """Scene-level SAM3 text prompt with the full ORPS prompt. Returns a list
    of (tight_bbox, score, bool_mask) sorted by descending score. Masks are
    SAM3's own binarisation (probability 0.5)."""
    W, H = image.size
    img_area = max(1, W * H)
    prev = sam3_processor.confidence_threshold
    sam3_processor.confidence_threshold = score_thresh
    try:
        state = sam3_processor.set_image(image)
        out = sam3_processor.set_text_prompt(state=state, prompt=prompt)
    finally:
        sam3_processor.confidence_threshold = prev

    masks_t, scores_t = out.get("masks"), out.get("scores")
    if masks_t is None or scores_t is None or len(scores_t) == 0:
        return []
    masks_np = masks_t.detach().float().cpu().numpy() if hasattr(masks_t, "detach") else np.asarray(masks_t)
    scores_np = scores_t.detach().float().cpu().numpy() if hasattr(scores_t, "detach") else np.asarray(scores_t)
    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np[:, 0]
    if masks_np.ndim == 2:
        masks_np = masks_np[None]

    cands = []
    for i in np.argsort(-scores_np.reshape(-1)):
        s = float(scores_np.reshape(-1)[i])
        if s < score_thresh:
            continue
        m = masks_np[i] > 0
        if not m.any() or m.sum() / img_area > max_area_ratio:
            continue
        bbox = mask_to_tight_bbox(m)
        if bbox is not None:
            cands.append((bbox, s, m))
    return cands


# ── Grounding DINO (object boxes) ─────────────────────────────────────────────
def build_grounding_dino(model_id: str, device: str):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    print(f"Loading Grounding DINO from {model_id} ...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id, dtype=torch.float32).to(device).eval()
    return model, processor


def gd_detect_all(gd_model, gd_processor, image: Image.Image, object_class: str,
                  box_thresh: float, text_thresh: float, nms_iou: float, device: str):
    """All boxes above threshold after NMS, as [(box_xyxy, score)] by score."""
    import torchvision
    text = object_class.lower().strip()
    if not text.endswith("."):
        text += "."
    inputs = gd_processor(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gd_model(**inputs)
    res = gd_processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=box_thresh,
        text_threshold=text_thresh, target_sizes=[image.size[::-1]])[0]
    boxes, scores = res.get("boxes"), res.get("scores")
    if boxes is None or len(boxes) == 0:
        return []
    boxes_t, scores_t = boxes.detach().cpu().float(), scores.detach().cpu().float()
    keep = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=nms_iou)
    b, s = boxes_t[keep].numpy().tolist(), scores_t[keep].numpy().tolist()
    order = sorted(range(len(s)), key=lambda i: -s[i])
    return [(b[i], s[i]) for i in order]


# ── SAG on one crop (no ground truth) ─────────────────────────────────────────
def sag_on_crop(crop: Image.Image, prompt: str, models, cfg,
                init_mask: np.ndarray | None = None):
    """Run the released SAG click loop on a crop (SAG in Alg. 1 of the paper).

    SAG starts from ``init_mask`` (the seed, for SAG-refine) or from an empty
    mask (SAG-from-scratch). Before each click it stops if the policy's
    predicted gain is below --delta_min; after applying a click it stops if the
    predicted next IoU exceeds --tau_iou; it applies at most --max_steps clicks.
    The returned mask is the mask after the last applied click, or the seed if
    no click was applied. Returns (mask or None, info)."""
    vlm, vlm_proc, sam3, sam3_proc, device = models
    seeded = init_mask is not None and init_mask.any()
    steps = run_affordgen(
        crop, prompt, vlm, vlm_proc, sam3, sam3_proc, device=device,
        max_steps=cfg.max_steps,
        sam3_thresh=cfg.sam3_thresh,
        gt_mask=None,
        init_mask=init_mask if seeded else None,
        init_pred_iou=cfg.seed_pred_iou if seeded else None,
        use_init_as_mask_input=seeded and cfg.seed_as_sam3_mask_input,
        delta_min=cfg.delta_min,
        tau_iou=cfg.tau_iou,
        gt_early_stop=False,
    )
    if not steps:
        return None, {"reason": "no_steps"}

    seed_entry = steps[0] if steps[0].get("step_idx") == -1 else None
    clicks = steps[1:] if seed_entry is not None else steps
    last = steps[-1]
    mask = last["mask"]
    selected = "seed" if last.get("step_idx") == -1 else f"click_{last['step_idx']}"
    return mask, {
        "n_clicks": len(clicks),
        "selected": selected,
        "vlm_seed_score": seed_entry.get("vlm_seed_score") if seed_entry is not None else None,
        "final_pred_iou": last.get("predicted_next_iou") if clicks else None,
        "clicks": [{"col": s["col"], "row": s["row"],
                    "is_positive": bool(s["is_positive"]),
                    "current_iou": s.get("current_iou"),
                    "predicted_next_iou": s.get("predicted_next_iou")} for s in clicks],
    }


def _scene_clicks(info, offset):
    return [dict(c, col=c["col"] + offset[0], row=c["row"] + offset[1])
            for c in info.get("clicks", [])]


# ── MAG on one (image, prompt) ────────────────────────────────────────────────
def run_mag(image: Image.Image, prompt: str, object_class: str, models, gd, cfg):
    """Returns (instances, routing_info). Each instance carries a scene-size
    bool mask plus its branch and provenance."""
    W, H = image.size
    _, _, _, sam3_proc, device = models
    gd_model, gd_proc = gd

    cands = sam3_text_candidates(image, prompt, sam3_proc,
                                 cfg.sam3_candidate_thresh, cfg.max_box_area_ratio)

    def detect():
        dets = gd_detect_all(gd_model, gd_proc, image, object_class,
                             cfg.box_thresh, cfg.text_thresh, cfg.nms_iou, device)
        return filter_oversized_boxes(dets, image.size, cfg.max_box_area_ratio)

    if cfg.routing == "paper":
        dets = detect()
        matches = match_candidates_to_boxes([c[0] for c in cands], [d[0] for d in dets],
                                            cfg.match_metric, cfg.match_thresh)
    else:  # sam3_first: the detector is only a fallback when SAM3 finds nothing
        dets = [] if cands else detect()
        matches = [None] * len(cands)

    instances = []

    # SAM3 candidates: direct accept or SAG-refine
    for (cbox, score, m), j in zip(cands, matches):
        base = {"sam3_score": score, "sam3_box_xyxy": cbox,
                "gdino_box_xyxy": [float(v) for v in dets[j][0]] if j is not None else None,
                "gdino_score": float(dets[j][1]) if j is not None else None}
        if score >= cfg.tau:
            instances.append(dict(base, branch=BRANCH_DIRECT, mask=m,
                                  crop_box_xyxy=None))
            continue
        keep = dilate(m, cfg.dilate_kernel, cfg.dilate_iters)
        if j is not None:
            crop_box = dets[j][0]
        elif cfg.routing == "paper":
            crop_box = mask_to_tight_bbox(keep)     # no matched box: dilated seed extent
        else:
            crop_box = cbox                         # sam3_first: tight seed box
        crop, off = crop_with_margin(image, crop_box, margin=cfg.crop_margin)
        seed_c = crop_mask(m, off, crop.size)
        if cfg.mask_out:
            crop = gray_mask_out(crop, crop_mask(keep, off, crop.size), cfg.background_fill)
        mask_c, info = sag_on_crop(crop, prompt, models, cfg, init_mask=seed_c)
        if mask_c is None:
            mask_c, info = seed_c, dict(info, selected="seed")
        cb = [off[0], off[1], off[0] + crop.size[0], off[1] + crop.size[1]]
        instances.append(dict(base, branch=BRANCH_REFINE,
                              mask=paste_mask_back(mask_c, off, image.size),
                              crop_box_xyxy=cb,
                              sag={**info, "clicks": _scene_clicks(info, off)}))

    # Unmatched detector boxes: SAG from an empty mask
    matched = {j for j in matches if j is not None}
    for j, (dbox, dscore) in enumerate(dets):
        if j in matched:
            continue
        crop, off = crop_with_margin(image, dbox, margin=cfg.crop_margin)
        mask_c, info = sag_on_crop(crop, prompt, models, cfg, init_mask=None)
        if mask_c is None:
            continue
        cb = [off[0], off[1], off[0] + crop.size[0], off[1] + crop.size[1]]
        instances.append({"branch": BRANCH_SCRATCH, "sam3_score": None,
                          "sam3_box_xyxy": None,
                          "gdino_box_xyxy": [float(v) for v in dbox],
                          "gdino_score": float(dscore),
                          "mask": paste_mask_back(mask_c, off, image.size),
                          "crop_box_xyxy": cb,
                          "sag": {**info, "clicks": _scene_clicks(info, off)}})

    # Neither SAM3 nor the detector found anything: optional whole-image SAG
    if not cands and not dets and cfg.whole_image_fallback:
        mask_f, info = sag_on_crop(image, prompt, models, cfg, init_mask=None)
        if mask_f is not None:
            instances.append({"branch": BRANCH_WHOLE, "sam3_score": None,
                              "sam3_box_xyxy": None, "gdino_box_xyxy": None,
                              "gdino_score": None, "mask": mask_f.astype(bool),
                              "crop_box_xyxy": [0, 0, W, H],
                              "sag": info})

    # Drop empty masks: they carry no region.
    instances = [i for i in instances if i["mask"].any()]
    routing = {"object_class": object_class,
               "n_sam3_candidates": len(cands), "n_gdino_boxes": len(dets),
               "n_matched_boxes": len(matched)}
    return instances, routing


# ── visualisation ─────────────────────────────────────────────────────────────
_PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
            (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
            (250, 190, 190), (0, 128, 128)]
_TAG = {BRANCH_DIRECT: "A", BRANCH_REFINE: "R", BRANCH_SCRATCH: "S", BRANCH_WHOLE: "W"}


def save_overlay(image: Image.Image, instances, prompt: str, out_path: Path):
    """One colour per instance, white contours, and a tag per instance
    (A = direct accept, R = SAG-refine, S = SAG-from-scratch, W = whole image)."""
    arr = np.array(image.convert("RGB")).astype(np.float32)
    for k, inst in enumerate(instances):
        col = np.array(_PALETTE[k % len(_PALETTE)], np.float32)
        m = inst["mask"]
        arr[m] = arr[m] * 0.5 + col * 0.5
    out = np.clip(arr, 0, 255).astype(np.uint8)
    thick = max(2, round(max(image.size) / 500))
    for k, inst in enumerate(instances):
        m8 = inst["mask"].astype(np.uint8) * 255
        contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), thick, lineType=cv2.LINE_AA)
        if inst.get("gdino_box_xyxy") is not None:
            x1, y1, x2, y2 = [int(v) for v in inst["gdino_box_xyxy"]]
            cv2.rectangle(out, (x1, y1), (x2, y2), _PALETTE[k % len(_PALETTE)], thick)
        bb = mask_to_tight_bbox(inst["mask"])
        label = f"{k}:{_TAG.get(inst['branch'], '?')}"
        fs = max(0.6, max(image.size) / 1200)
        org = (bb[0], max(int(25 * fs), bb[1] - 6))
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0),
                    thick + 3, cv2.LINE_AA)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    thick, cv2.LINE_AA)
    fs = max(0.7, max(image.size) / 1100)
    cv2.putText(out, prompt, (10, int(35 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(out, prompt, (10, int(35 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), thick, cv2.LINE_AA)
    Image.fromarray(out).save(out_path)


# ── inputs ────────────────────────────────────────────────────────────────────
def load_jobs(args):
    """Returns [(image_path, [part_entry, ...])]. A part entry is a dict with
    'prompt' and optional object_name / part_name / affordance / tasks / split."""
    jobs = []
    if args.image:
        if not args.prompt:
            raise SystemExit("--image needs at least one --prompt")
        parts = [{"prompt": p, "object_name": args.object_class} for p in args.prompt]
        jobs.append((Path(args.image), parts))
        return jobs

    manifest = Path(args.manifest)
    root = manifest.parent
    for line in open(manifest, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        img = Path(row["image_path"])
        img = img if img.is_absolute() else root / img
        parts = []
        if row.get("part_list"):
            # A2A-Bench annotation schema: object / part / affordance / instruction
            for p in row["part_list"]:
                parts.append({"prompt": p.get("prompt") or f"{p['part']} of the {p['object']}",
                              "object_name": p.get("object"), "part_name": p.get("part"),
                              "affordance": p.get("affordance"),
                              "tasks": p.get("instruction") or p.get("tasks") or []})
        else:
            prompts = row.get("prompts") or [row.get("prompt") or row.get("description")]
            for p in prompts:
                if p:
                    parts.append({"prompt": p, "object_name": row.get("object_name"),
                                  "affordance": row.get("affordance"),
                                  "tasks": row.get("tasks") or []})
        for p in parts:
            p.setdefault("split", row.get("split"))
        if parts:
            jobs.append((img, parts))
    if args.n_images and args.n_images > 0:
        jobs = jobs[: args.n_images]
    return jobs


# ── main ──────────────────────────────────────────────────────────────────────
def build_argparser():
    ap = argparse.ArgumentParser(
        description="MAG: multi-instance affordance generation with the AffordGen "
                    "click policy, SAM3 and Grounding DINO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    io = ap.add_argument_group("inputs / outputs")
    io.add_argument("--ckpt", required=True, help="AffordGen checkpoint (LoRA or full)")
    io.add_argument("--sam3", required=True, help="SAM3 checkpoint, e.g. models/sam3/sam3.pt")
    io.add_argument("--gd_model_id", default="IDEA-Research/grounding-dino-base",
                    help="Grounding DINO model id or local directory (transformers)")
    io.add_argument("--image", default=None, help="single scene image")
    io.add_argument("--prompt", action="append", default=[],
                    help="ORPS prompt 'part of the object'; repeat for several parts")
    io.add_argument("--object_class", default=None,
                    help="detector text for --image mode (default: parsed from each prompt)")
    io.add_argument("--manifest", default=None,
                    help="JSONL with image_path plus prompts | prompt | part_list per line")
    io.add_argument("--n_images", type=int, default=0, help="cap on manifest images (0 = all)")
    io.add_argument("--out_dir", required=True)
    io.add_argument("--gpu", default="0")

    r = ap.add_argument_group("routing")
    r.add_argument("--routing", choices=["paper", "sam3_first"], default="paper",
                   help="paper: SAM3 candidates and Grounding DINO boxes are always both "
                        "computed and matched; unmatched boxes get SAG-from-scratch. "
                        "sam3_first: Grounding DINO only when SAM3 returns no candidate; "
                        "refine crops are the tight seed box.")
    r.add_argument("--sam3_candidate_thresh", type=float, default=0.5,
                   help="minimum SAM3 text score for a candidate mask m_i")
    r.add_argument("--tau", type=float, default=0.6,
                   help="direct-accept threshold: s_i >= tau keeps the SAM3 mask")
    r.add_argument("--match_metric", choices=["containment", "iou"], default="containment",
                   help="candidate-box to detector-box matching score")
    r.add_argument("--match_thresh", type=float, default=0.5,
                   help="minimum matching score for a candidate to claim a box")
    r.add_argument("--box_thresh", type=float, default=0.25, help="Grounding DINO box threshold")
    r.add_argument("--text_thresh", type=float, default=0.20, help="Grounding DINO text threshold")
    r.add_argument("--nms_iou", type=float, default=0.5)
    r.add_argument("--max_box_area_ratio", type=float, default=0.7,
                   help="drop boxes / SAM3 masks covering more of the image than this")
    r.add_argument("--crop_margin", type=float, default=0.0,
                   help="relative margin added around every crop box")
    r.add_argument("--no_whole_image_fallback", dest="whole_image_fallback",
                   action="store_false",
                   help="do not run SAG on the whole image when nothing is found")

    s = ap.add_argument_group("seeded refinement / SAG")
    s.add_argument("--dilate_kernel", type=int, default=51,
                   help="elliptical kernel K (pixels) for the gray mask-out; <=1 masks out "
                        "exactly outside the seed")
    s.add_argument("--dilate_iters", type=int, default=2)
    s.add_argument("--no_mask_out", dest="mask_out", action="store_false",
                   help="disable gray mask-out outside the dilated seed")
    s.add_argument("--background_fill", choices=list(GRAY), default="gray")
    s.add_argument("--delta_min", type=float, default=0.0,
                   help="Delta_min: SAG stops before a click whose predicted gain (predicted "
                        "next IoU minus the policy's current-IoU estimate) is below this")
    s.add_argument("--tau_iou", type=float, default=0.95,
                   help="tau_iou: SAG stops after a click whose predicted next IoU exceeds this")
    s.add_argument("--seed_pred_iou", type=float, default=0.95,
                   help="current-IoU value shown to the policy together with a seed mask")
    s.add_argument("--no_seed_mask_input", dest="seed_as_sam3_mask_input",
                   action="store_false",
                   help="do not pass the seed to SAM3 as mask_input at the first click")
    s.add_argument("--max_steps", type=int, default=8, help="click cap T_max")
    s.add_argument("--sam3_thresh", type=float, default=0.49,
                   help="threshold applied to SAM3 point-prompt masks")
    return ap


def main():
    args = build_argparser().parse_args()
    if not args.image and not args.manifest:
        raise SystemExit("give --image/--prompt or --manifest")

    gpu_id = int(args.gpu.split(",")[0])
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(args)
    print(f"{len(jobs)} image(s), {sum(len(p) for _, p in jobs)} prompt(s) -> {out_dir}")

    vlm, vlm_proc = build_vlm(args.ckpt, device)
    sam3, sam3_proc = build_sam3(args.sam3, gpu_id)
    gd = build_grounding_dino(args.gd_model_id, device)
    models = (vlm, vlm_proc, sam3, sam3_proc, device)

    config = {k: v for k, v in vars(args).items()
              if k not in ("image", "prompt", "manifest", "out_dir", "gpu", "n_images")}
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(config, f, indent=2)

    rec_path = out_dir / "records.jsonl"
    t0 = time.time()
    with open(rec_path, "a", encoding="utf-8") as rec_f:
        for ii, (img_path, parts) in enumerate(jobs):
            image = Image.open(img_path).convert("RGB")
            for part in parts:
                prompt = part["prompt"]
                part_name, obj_from_prompt = split_prompt(prompt)
                object_class = part.get("object_name") or obj_from_prompt
                t1 = time.time()
                instances, routing = run_mag(image, prompt, object_class, models, gd, args)

                sub = out_dir / img_path.stem / safe_name(prompt)
                sub.mkdir(parents=True, exist_ok=True)
                merged = np.zeros((image.size[1], image.size[0]), dtype=bool)
                inst_paths, inst_meta = [], []
                for k, inst in enumerate(instances):
                    p = sub / f"instance_{k:02d}.png"
                    Image.fromarray(inst["mask"].astype(np.uint8) * 255).save(p)
                    merged |= inst["mask"]
                    inst_paths.append(os.path.relpath(p, out_dir))
                    meta = {kk: vv for kk, vv in inst.items() if kk != "mask"}
                    meta["area"] = int(inst["mask"].sum())
                    meta["mask_path"] = inst_paths[-1]
                    inst_meta.append(meta)
                merged_p = sub / "merged.png"
                Image.fromarray(merged.astype(np.uint8) * 255).save(merged_p)
                save_overlay(image, instances, prompt, sub / "overlay.png")

                record = {
                    "image_path": os.path.relpath(img_path.resolve(), out_dir.resolve()),
                    "mask_path": os.path.relpath(merged_p, out_dir),
                    "instance_mask_paths": inst_paths,
                    "object_name": object_class,
                    "part_name": part.get("part_name") or part_name,
                    "part_phrase": prompt,
                    "affordance": part.get("affordance"),
                    "tasks": part.get("tasks") or [],
                    "source": "A2A-AffordGen-MAG",
                    "split": part.get("split"),
                    "mag": {"routing": args.routing, **routing,
                            "branch_counts": {b: sum(i["branch"] == b for i in instances)
                                              for b in (BRANCH_DIRECT, BRANCH_REFINE,
                                                        BRANCH_SCRATCH, BRANCH_WHOLE)},
                            "instances": inst_meta,
                            "seconds": round(time.time() - t1, 2)},
                }
                rec_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                rec_f.flush()
                print(f"[{ii + 1}/{len(jobs)}] {img_path.name} | '{prompt}' -> "
                      f"{len(instances)} instance(s) {record['mag']['branch_counts']} "
                      f"({record['mag']['seconds']} s)")
    print(f"Done in {time.time() - t0:.0f} s. Records: {rec_path}")


if __name__ == "__main__":
    main()
