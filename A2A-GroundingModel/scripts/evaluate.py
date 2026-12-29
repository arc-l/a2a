#!/usr/bin/env python3
"""Evaluate A2A-GroundingModel on a manifest: gIoU, cIoU, P@50, P@50-95.

The predicted mask for a query is the union of all detections whose score
passes --threshold; it is compared with the union of the reference masks.

Manifest formats
  * JSON Lines (``.jsonl``), one query per line, paths relative to --root
    (default: the manifest's directory):
        {"image_path": ..., "mask_path": ..., "instruction": ...}
    Without ``mask_path``, the union of ``instance_mask_paths`` is the reference. Without ``instruction``, the query text is taken from A2A
    training-pool fields: ``tasks[--task_index]`` for --query trps, ``part_phrase``
    for --query orps.
  * COCO-style JSON (``.json``, as written by prepare_training_data.py) with ``text_inst_input`` per image and RLE
    annotations; --query trps uses ``complex_query[0]``, orps ``simple_query[0]``.
    All annotations of an image are merged into one reference mask.

Example:
    python scripts/evaluate.py --checkpoint checkpoints/A2A-GroundingModel.pt \
        --manifest data/eval/trps.jsonl --query trps --out_dir outputs/eval_trps
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from a2a_grounding.metrics import intersection_union, summarize  # noqa: E402


def load_binary(path):
    return np.array(Image.open(path).convert("L")) > 0


def read_jsonl(path, root, query, task_index):
    items = []
    with open(path) as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            text = r.get("instruction")
            if text is None:
                text = r["tasks"][task_index] if query == "trps" else r["part_phrase"]
            masks = [r["mask_path"]] if r.get("mask_path") else r["instance_mask_paths"]
            items.append({"id": r.get("id", n), "image": os.path.join(root, r["image_path"]),
                          "masks": [os.path.join(root, m) for m in masks], "rle": None, "text": text})
    return items


def read_coco(path, root, query):
    with open(path) as f:
        data = json.load(f)
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a["segmentation"])
    key = "complex_query" if query == "trps" else "simple_query"
    items = []
    for im in data["images"]:
        texts = im["text_inst_input"].get(key) or []
        if not texts or not anns[im["id"]]:
            continue
        items.append({"id": im["id"], "image": os.path.join(root, im["file_name"]), "masks": None,
                      "rle": anns[im["id"]], "text": texts[0], "size": (im["height"], im["width"])})
    return items


def reference_mask(item):
    if item["rle"] is None:
        return np.logical_or.reduce([load_binary(p) for p in item["masks"]])
    from pycocotools import mask as mask_utils
    h, w = item["size"]
    out = np.zeros((h, w), dtype=bool)
    for seg in item["rle"]:
        if isinstance(seg, list):
            seg = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
        elif isinstance(seg.get("counts"), list):
            seg = mask_utils.frPyObjects(seg, h, w)
        elif isinstance(seg["counts"], str):
            seg = dict(seg, counts=seg["counts"].encode("ascii"))
        out |= mask_utils.decode(seg).astype(bool)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True, help=".jsonl manifest or COCO-style .json")
    ap.add_argument("--root", default=None, help="directory paths in the manifest are relative to")
    ap.add_argument("--query", choices=["trps", "orps"], default="trps")
    ap.add_argument("--task_index", type=int, default=0, help="which entry of `tasks` to use (jsonl, trps)")
    ap.add_argument("--route", choices=["task", "oracle"], default="task",
                    help="model route; deployment uses the task route for every query")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out_dir", default="outputs/eval")
    ap.add_argument("--save_masks", action="store_true", help="also write predicted masks as PNG")
    ap.add_argument("--bpe_path", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt_inject", choices=["pre", "post"], default="post",
                    help="where the visual prompt is added in ViT blocks 21-31 (reconstruction choice)")
    ap.add_argument("--no_visual_prompt", action="store_true",
                    help="skip the text-conditioned visual prompts (adapters only)")
    args = ap.parse_args()

    root = args.root or os.path.dirname(os.path.abspath(args.manifest))
    if args.manifest.endswith(".jsonl"):
        items = read_jsonl(args.manifest, root, args.query, args.task_index)
    else:
        items = read_coco(args.manifest, root, args.query)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} queries from {args.manifest}")

    from a2a_grounding import build_a2a_grounding_model
    from a2a_grounding.predictor import GroundingPredictor

    model = build_a2a_grounding_model(checkpoint_path=args.checkpoint, bpe_path=args.bpe_path, device=args.device,
                                      use_visual_prompt=not args.no_visual_prompt,
                                      prompt_inject=args.prompt_inject)
    predictor = GroundingPredictor(model, threshold=args.threshold, device=args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_masks:
        os.makedirs(os.path.join(args.out_dir, "masks"), exist_ok=True)

    pairs, rows, t0 = [], [], time.time()
    for start in range(0, len(items), args.batch_size):
        chunk = items[start: start + args.batch_size]
        images = [Image.open(it["image"]).convert("RGB") for it in chunk]
        outs = predictor.predict(images, [it["text"] for it in chunk], route=args.route)
        for it, out in zip(chunk, outs):
            ref = reference_mask(it)
            inter, union = intersection_union(out["mask"], ref)
            pairs.append((inter, union))
            rows.append({"id": it["id"], "image": os.path.relpath(it["image"], root), "query": it["text"],
                         "iou": inter / union if union else 1.0, "intersection": inter, "union": union,
                         "num_detections": int(len(out["scores"]))})
            if args.save_masks:
                Image.fromarray(out["mask"].astype(np.uint8) * 255).save(
                    os.path.join(args.out_dir, "masks", f"{it['id']}.png"))
        print(f"  {len(pairs)}/{len(items)}  running gIoU={summarize(pairs)['gIoU']:.2f}", flush=True)

    metrics = summarize(pairs)
    metrics.update(query=args.query, route=args.route, threshold=args.threshold,
                   manifest=os.path.basename(args.manifest), seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.out_dir, "per_query.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
