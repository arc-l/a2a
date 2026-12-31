#!/usr/bin/env python3
"""
Reference loader for A2A-Bench.

Loads the released grounding training pool or historical annotations, resolves
image / mask paths, and (with --stats) prints a quick summary. Only the standard
library is required.

Released training layout (see README.md "Download"):

    <root>/
      A2A-Bench-training-pool/train.jsonl
      assets/

Evaluation sets (`--split eval`):

    <root>/
      eval/{SAG,MAG,TRPS}/{manifest.jsonl, images/, masks/}

Historical layouts, for the other split options:

    <root>/
      InstructPart/{data_all.json, images/, masks/}
      train/annotations.json

Examples:
    python load_a2a_bench.py --root ./extracted/A2A-Training --split training-pool --stats
    python load_a2a_bench.py --root ./A2A-Bench-data --split instructpart --stats
    python load_a2a_bench.py --root . --split eval --stats
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def load_training_pool(root: Path):
    """Yield grounding records from the shared-assets training ZIP release."""
    manifest = root / "A2A-Bench-training-pool" / "train.jsonl"
    base = manifest.parent.resolve()

    def asset_path(relative):
        # Normalize ../assets without stat-ing every image on network storage.
        return Path(os.path.abspath(base / relative))

    with manifest.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            yield {
                "image": asset_path(rec["image_path"]),
                "mask": asset_path(rec["mask_path"]),
                "object": rec.get("object_name"),
                "part": rec.get("part_name"),
                "affordance": rec.get("affordance"),
                "action": rec.get("action"),
                "instructions": rec.get("tasks", []),
                "instance_masks": [
                    asset_path(path)
                    for path in rec.get("instance_mask_paths", [])
                ],
                "source": rec.get("source"),
                "record": rec,
            }


def load_instructpart(root: Path, split: str = "instructpart"):
    """Yield (image_path, part_dict) records from an InstructPart-style file.

    `split` is one of: instructpart (-> InstructPart/data_all.json) or
    train (-> train/annotations.json).
    """
    if split == "train":
        ann_file = root / "train" / "annotations.json"
        img_dir = root / "train" / "images"
        mask_dir = root / "train" / "masks"
    else:
        ann_file = root / "InstructPart" / "data_all.json"
        img_dir = root / "InstructPart" / "images"
        mask_dir = root / "InstructPart" / "masks"

    records = json.loads(ann_file.read_text())
    for rec in records:
        image_path = img_dir / rec["image_path"]
        for part in rec.get("part_list", []):
            yield {
                "image": image_path,
                "object": part.get("object"),
                "part": part.get("part"),
                "affordance": part.get("affordance"),
                "action": part.get("action"),
                "instructions": part.get("instruction", []),
                # mask naming may vary by release; resolve_mask() tries a few.
                "mask": resolve_mask(mask_dir, rec, part),
            }


def resolve_mask(mask_dir: Path, rec: dict, part: dict):
    """Best-effort mask path resolution. Adjust to the hosted release's naming."""
    stem = Path(rec["image_path"]).stem
    candidates = [
        mask_dir / f"{stem}.png",
        mask_dir / f"{stem}-{part.get('object')}-{part.get('part')}.png",
        mask_dir / f"{stem}_{part.get('part')}.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]  # default guess; may not exist until data is downloaded


def load_eval_sets(root: Path):
    """Yield queries of the SAG, MAG and TRPS sets from eval/<set>/manifest.jsonl."""
    for name in ("SAG", "MAG", "TRPS"):
        base = root / "eval" / name
        with (base / "manifest.jsonl").open() as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                yield {
                    "set": name,
                    "id": rec["id"],
                    "image": base / rec["image_path"],
                    "gt_mask": base / rec["mask_path"],
                    "part_phrase": rec["part_phrase"],
                    "query": rec["tasks"][0] if rec["tasks"] else rec["part_phrase"],
                }


def main():
    ap = argparse.ArgumentParser(description="A2A-Bench reference loader")
    ap.add_argument("--root", type=Path, required=True, help="dataset root dir")
    ap.add_argument("--split", choices=["training-pool", "instructpart", "train", "eval"],
                    default="instructpart")
    ap.add_argument("--stats", action="store_true", help="print a summary")
    ap.add_argument("--limit", type=int, default=0, help="print first N records")
    args = ap.parse_args()

    if args.split == "eval":
        records = list(load_eval_sets(args.root))
        if args.stats:
            for name, n in Counter(r["set"] for r in records).items():
                print(f"[eval] {name}: {n} queries")
        for r in records[: args.limit or 0]:
            print(f"{r['id']}: {r['query']} -> {r['gt_mask'].name}")
        return

    records = list(load_training_pool(args.root) if args.split == "training-pool"
                   else load_instructpart(args.root, args.split))
    if args.stats:
        affs = Counter(r["affordance"] for r in records)
        objs = Counter(r["object"] for r in records)
        imgs = {str(r["image"]) for r in records}
        print(f"[{args.split}] {len(records)} part instances over {len(imgs)} images")
        print(f"  unique objects:     {len(objs)}")
        print(f"  unique affordances: {len(affs)}")
        print("  top affordances:   ", dict(affs.most_common(10)))
    for r in records[: args.limit or 0]:
        action = f"/{r['action']}" if r.get("action") else ""
        print(f"{r['object']}/{r['part']} [{r['affordance']}{action}] "
              f"<- {r['image'].name}  ({len(r['instructions'])} instructions)")


if __name__ == "__main__":
    main()
