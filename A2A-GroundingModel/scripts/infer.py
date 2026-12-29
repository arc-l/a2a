#!/usr/bin/env python3
"""Predict the task-conditioned part mask for one or more (image, instruction) pairs.

Example:
    python scripts/infer.py --checkpoint checkpoints/A2A-GroundingModel.pt \
        --image kitchen.jpg --instruction "open the microwave oven" --out_dir outputs/demo

Writes, per pair: ``<name>_mask.png`` (union of detections above --threshold),
``<name>_overlay.jpg`` and ``<name>.json`` (scores and per-detection boxes).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def overlay(image: Image.Image, mask: np.ndarray, color=(255, 64, 64), alpha=0.5) -> Image.Image:
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    arr[mask] = (1 - alpha) * arr[mask] + alpha * tint
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="A2A-GroundingModel.pt")
    ap.add_argument("--image", nargs="+", required=True, help="image path(s)")
    ap.add_argument("--instruction", nargs="+", required=True,
                    help="task instruction(s); one per image, or one shared by all images")
    ap.add_argument("--out_dir", default="outputs/infer")
    ap.add_argument("--threshold", type=float, default=0.5, help="detection score threshold")
    ap.add_argument("--route", choices=["task", "oracle"], default="task",
                    help="task = TRPS route used at deployment; oracle = ORPS route (part names)")
    ap.add_argument("--bpe_path", default=None, help="SAM3 BPE vocabulary (default: the one in the sam3 package)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt_inject", choices=["pre", "post"], default="post",
                    help="where the visual prompt is added in ViT blocks 21-31 (reconstruction choice)")
    ap.add_argument("--no_visual_prompt", action="store_true",
                    help="skip the text-conditioned visual prompts (adapters only)")
    args = ap.parse_args()

    instructions = args.instruction * len(args.image) if len(args.instruction) == 1 else args.instruction
    if len(instructions) != len(args.image):
        ap.error("give one instruction per image, or a single instruction")

    import torch
    from a2a_grounding import build_a2a_grounding_model
    from a2a_grounding.predictor import GroundingPredictor

    model = build_a2a_grounding_model(checkpoint_path=args.checkpoint, bpe_path=args.bpe_path, device=args.device,
                                      use_visual_prompt=not args.no_visual_prompt,
                                      prompt_inject=args.prompt_inject)
    predictor = GroundingPredictor(model, threshold=args.threshold, device=args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    for path, instruction in zip(args.image, instructions):
        image = Image.open(path).convert("RGB")
        t0 = time.time()
        res = predictor.predict([image], [instruction], route=args.route)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t0
        name = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray(res["mask"].astype(np.uint8) * 255).save(os.path.join(args.out_dir, f"{name}_mask.png"))
        overlay(image, res["mask"]).save(os.path.join(args.out_dir, f"{name}_overlay.jpg"), quality=90)
        boxes = []
        for m in res["masks"]:
            ys, xs = np.nonzero(m)
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None)
        info = {"image": path, "instruction": instruction, "route": args.route, "threshold": args.threshold,
                "num_detections": int(len(res["scores"])), "scores": [float(s) for s in res["scores"]],
                "boxes_xyxy": boxes, "mask_pixels": int(res["mask"].sum()), "seconds": round(dt, 3)}
        with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info))


if __name__ == "__main__":
    main()
