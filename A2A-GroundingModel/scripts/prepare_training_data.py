#!/usr/bin/env python3
"""Convert the A2A-Bench training pool manifest into the A2A-GroundingModel training JSON.

Input: ``A2A-Training/A2A-Bench-training-pool/train.jsonl`` from the A2A training
release (one record per image / functional part; paths relative to the manifest
directory). Each record provides

    image_path, mask_path (union mask), instance_mask_paths (optional),
    object_name, part_phrase (ORPS query), tasks (TRPS queries), source

Output: a COCO-style JSON (the format read by the SAM3-I data pipeline,
``Sam3ImageDataset``).
Every record becomes one image entry with

    text_inst_input = {"concept": [object_name],
                       "simple_query": [part_phrase],      # oracle route (ORPS)
                       "complex_query": tasks}             # task route (TRPS)

and one annotation per instance mask (the union mask is used as a single
instance when no instance masks are listed). ``file_name`` is relative to
``--image_root`` (default: the ``A2A-Training`` directory that contains
``assets/``).

Example:
    python scripts/prepare_training_data.py \
        --manifest data/A2A-Training/A2A-Bench-training-pool/train.jsonl \
        --output data/a2a_train/a2a_grounding_train.json
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm


def load_mask(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 0


def encode(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def bbox_xywh(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="A2A-Bench-training-pool/train.jsonl")
    ap.add_argument("--output", required=True, help="output COCO-style training JSON")
    ap.add_argument("--image_root", default=None,
                    help="directory file_name is made relative to (default: parent of the manifest directory)")
    ap.add_argument("--sources", nargs="*", default=None, help="keep only these `source` values")
    ap.add_argument("--allow_missing_tasks", action="store_true",
                    help="keep records without TRPS tasks (usable for stage I only)")
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N kept records")
    args = ap.parse_args()

    manifest_dir = os.path.dirname(os.path.abspath(args.manifest))
    image_root = os.path.abspath(args.image_root or os.path.dirname(manifest_dir))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(manifest_dir, p))

    with open(args.manifest) as f:
        records = [json.loads(line) for line in f if line.strip()]

    images, annotations, skipped = [], [], Counter()
    for rec in tqdm(records, desc="records"):
        if args.limit is not None and len(images) >= args.limit:
            break
        if args.sources and rec.get("source") not in args.sources:
            skipped["source"] += 1
            continue
        tasks = [t for t in rec.get("tasks") or [] if t and t.strip()]
        if not tasks and not args.allow_missing_tasks:
            skipped["no_tasks"] += 1
            continue
        part = rec.get("part_phrase") or rec.get("part_name")
        if not part:
            skipped["no_part_phrase"] += 1
            continue
        img_path = resolve(rec["image_path"])
        mask_paths = [resolve(p) for p in rec.get("instance_mask_paths") or []] or [resolve(rec["mask_path"])]
        masks = [m for m in (load_mask(p) for p in mask_paths) if m.any()]
        if not masks:
            skipped["empty_mask"] += 1
            continue
        h, w = masks[0].shape
        with Image.open(img_path) as im:
            if im.size != (w, h):
                skipped["size_mismatch"] += 1
                continue
        image_id = len(images) + 1
        images.append({
            "id": image_id,
            "file_name": os.path.relpath(img_path, image_root),
            "width": w,
            "height": h,
            "text_inst_input": {
                "concept": [rec.get("object_name") or part],
                "simple_query": [part],
                "complex_query": tasks or [part],
            },
            "source": rec.get("source"),
        })
        for m in masks:
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": encode(m),
                "area": float(m.sum()),
                "bbox": bbox_xywh(m),
                "iscrowd": 0,
            })

    out = {
        "info": {"description": "A2A-Bench training pool, COCO-style A2A-GroundingModel training JSON", "manifest": os.path.basename(args.manifest)},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "object"}],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"images={len(images)} annotations={len(annotations)} skipped={dict(skipped)}")
    print(f"image_root for training (paths.image_root): {image_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
