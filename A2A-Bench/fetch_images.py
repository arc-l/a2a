#!/usr/bin/env python3
"""Download the Objects365 and EgoObjects images used by A2A-Bench and rebuild the files made from them.

The terms of these two datasets do not allow us to redistribute their images. Our archives
therefore contain our annotations only, and this script completes a folder in place:

  Objects365   reads only the images we use from the original archives (about 3 GB of traffic
               for the training data instead of 350 GB), checks them, then redraws the object
               crops and the click overlays.
  EgoObjects   takes the images from EgoObjectsV1_images.zip, which you get from Meta after
               accepting its license, and the part masks from the public RAGNet release, then
               redraws the click overlays.

Requirements: Python 3.9+, numpy, pillow, pycocotools.

  # evaluation sets
  python fetch_images.py --root A2A-Bench/eval --accept-terms --egoobjects EgoObjectsV1_images.zip
  # training data
  python fetch_images.py --root extracted/A2A-Training --accept-terms --egoobjects EgoObjectsV1_images.zip

Finished files are kept, so the script can be stopped and started again. --egoobjects also accepts
the download link of the zip file; only the images we use are then read from it. Leave the option
out to fetch Objects365 only. --check lists what is still missing.
"""
import argparse
import collections
import hashlib
import io
import json
import os
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

OBJECTS365 = ("https://dorc.ks3-cn-beijing.ksyun.com/data-set/"
              "2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86/train/patch{}.tar.gz")
RAGNET = ("https://huggingface.co/datasets/Dongming97/RAGNet/resolve/"
          "65c4b0d8e93c8fe994ded909fdfb0bed89723d8d/data.zip")
TERMS = """The images belong to their original datasets. Please read and accept their terms first:
  Objects365  https://www.objects365.org/download.html  (academic use only, no redistribution)
  EgoObjects  https://ai.meta.com/datasets/egoobjects-downloads/  (EgoObjects Dataset License Agreement)
Run the script again with --accept-terms once you have done so."""


# ---------------------------------------------------------------- files and network

def load(root, name):
    path = root / "rebuild" / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save(path, data):
    """Write through a temporary file, so that an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def read_range(url, start, length, tries=6):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
            with urllib.request.urlopen(request, timeout=60) as reply:
                if reply.status != 206:
                    raise OSError("the server does not support partial downloads")
                return reply.read()
        except (OSError, urllib.error.URLError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404):
                raise
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP with read-ahead, enough for zipfile."""

    def __init__(self, url, block=8 << 20):
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            if reply.status != 206:
                raise OSError("the server does not support partial downloads; download the zip file instead")
            self.size = int(reply.headers["Content-Range"].rsplit("/", 1)[1])
        self.url, self.block, self.pos, self.start, self.data = url, block, 0, 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.start <= self.pos and self.pos + n <= self.start + len(self.data)):
            self.start = self.pos
            self.data = read_range(self.url, self.pos, min(max(n, self.block), self.size - self.pos))
        offset = self.pos - self.start
        self.pos += n
        return self.data[offset:offset + n]


class Progress:
    def __init__(self, label, total):
        self.label, self.total, self.done, self.last = label, total, 0, 0.0
        self.lock = threading.Lock()

    def step(self, n=1):
        with self.lock:
            self.done += n
            now = time.time()
            if now - self.last > 5 or self.done == self.total:
                self.last = now
                print(f"  {self.label}: {self.done:,} / {self.total:,}", flush=True)


# ---------------------------------------------------------------- Objects365 images

def block_prefix(bits):
    """A valid deflate block whose length is `bits` modulo 8, and the number of bytes it decodes to.

    The archives are read from the middle, where a block may start inside a byte. Python's zlib
    cannot start there, so the missing bits are filled with a short block of dummy bytes.
    """
    dummies = (bits - 2) % 8
    stream = "010" + "110010000" * dummies + "0000000"
    return sum(1 << i for i, bit in enumerate(stream) if bit == "1"), len(stream), dummies


def read_member(url, size, at):
    """Return one file of a .tar.gz without reading the archive from its beginning."""
    block, unused, block_out, data = at
    need = data - block_out + size
    first = block - (1 if unused else 0)
    budget = int(need * 1.01) + 65536
    while True:
        raw, prefix, dummies = read_range(url, first, budget), b"", 0
        if block_out == 0:
            out = zlib.decompressobj(31).decompress(read_range(url, 0, budget), need)
        else:
            if unused:
                bits = 8 - unused
                value, length, dummies = block_prefix(bits)
                whole = length // 8
                value |= ((raw[0] >> bits) << bits) << (8 * whole)
                prefix, raw = value.to_bytes(whole + 1, "little"), raw[1:]
            inflate = zlib.decompressobj(-15, zdict=b"\0" * 32768)
            out = inflate.decompress(prefix + raw, need + dummies)[dummies:]
        if len(out) >= need or budget > 2 * need + (1 << 20):
            return out[data - block_out:data - block_out + size]
        budget *= 2


def fetch_objects365(root, workers, local):
    rows = [r for r in load(root, "objects365_images.jsonl") if not all((root / p).exists() for p in r["paths"])]
    if not rows:
        return []
    print(f"Objects365: {len(rows):,} images to get")
    have = {}
    if local:
        have = {p.name: p for p in Path(local).rglob("objects365_v*.jpg")}
        print(f"  {len(have):,} images found in {local}")
    progress, failed = Progress("images", len(rows)), []

    def finish(row, data):
        ok = hashlib.sha256(data).hexdigest() == row["sha256"]
        if ok:
            for path in row["paths"]:
                save(root / path, data)
        return ok

    def get(row):
        try:
            if row["name"] in have and finish(row, have[row["name"]].read_bytes()):
                ok = True
            else:
                ok = bool(row["at"]) and finish(row, read_member(OBJECTS365.format(row["patch"]), row["size"], row["at"]))
        except (OSError, zlib.error, IndexError) as error:
            print(f"  {row['name']}: {error}", flush=True)
            ok = False
        if ok:
            progress.step()
        else:
            failed.append(row)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, rows))

    # Anything left is read by going through its archive from the start.
    left = collections.defaultdict(dict)
    for row in failed:
        left[row["patch"]][row["name"]] = row
    for patch, wanted in sorted(left.items()):
        print(f"  reading the whole archive patch{patch} for {len(wanted)} image(s)", flush=True)
        try:
            with urllib.request.urlopen(OBJECTS365.format(patch), timeout=60) as reply, \
                    tarfile.open(fileobj=reply, mode="r|gz") as archive:
                for member in archive:
                    name = os.path.basename(member.name)
                    if name in wanted and finish(wanted[name], archive.extractfile(member).read()):
                        del wanted[name]
                        progress.step()
                        if not wanted:
                            break
        except (OSError, tarfile.TarError, zlib.error, EOFError) as error:
            print(f"  patch{patch}: {error}", flush=True)
    return [name for wanted in left.values() for name in wanted]


# ---------------------------------------------------------------- EgoObjects images and masks

def open_zip(source, block):
    remote = str(source).startswith(("http://", "https://"))
    return zipfile.ZipFile(RemoteFile(source, block) if remote else source)


def fetch_egoobjects(root, source):
    rows = load(root, "egoobjects_images.jsonl")
    masks = [r for r in rows if not all((root / p).exists() for p in r["mask_paths"])]
    images = [r for r in rows if not all((root / p).exists() for p in r["paths"])]
    failed = []
    if images:
        print(f"EgoObjects: {len(images):,} images to get")
        with open_zip(source, 1 << 20) as archive:
            members = {os.path.basename(i.filename): i for i in archive.infolist() if i.filename.endswith(".jpg")}
            failed += [r["name"] for r in images if r["name"] not in members]
            images = sorted((r for r in images if r["name"] in members), key=lambda r: members[r["name"]].header_offset)
            progress = Progress("images", len(images))
            for row in images:
                data = archive.read(members[row["name"]])
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    failed.append(row["name"])
                    continue
                for path in row["paths"]:
                    save(root / path, data)
                progress.step()
    if masks:
        print(f"EgoObjects: {len(masks):,} part masks to get from RAGNet")
        with open_zip(RAGNET, 8 << 20) as archive:
            masks.sort(key=lambda r: archive.getinfo(r["ragnet_mask"]).header_offset)
            progress = Progress("masks", len(masks))
            for row in masks:
                mask = np.array(Image.open(io.BytesIO(archive.read(row["ragnet_mask"]))).convert("L")) > 127
                buffer = io.BytesIO()
                Image.fromarray(mask.astype(np.uint8) * row["mask_value"]).save(buffer, "PNG")
                for path in row["mask_paths"]:
                    save(root / path, buffer.getvalue())
                progress.step()
    return failed


# ---------------------------------------------------------------- crops and overlays

def encode(pixels):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def make_crops(job):
    root, image, rows = job
    pixels = np.array(Image.open(root / image).convert("RGB"))
    for row in rows:
        x1, y1, x2, y2 = row["box"]
        save(root / row["path"], encode(pixels[y1:y2, x1:x2]))
    return len(rows)


def make_overlays(job):
    from pycocotools import mask as coco
    root, image, rows = job
    pixels = np.array(Image.open(root / image).convert("RGB")).astype(np.float32)
    for row in rows:
        mask = coco.decode({"counts": row["mask"]["counts"].encode(), "size": row["mask"]["size"]}).astype(bool)
        drawn = pixels.copy()
        drawn[mask] = drawn[mask] * 0.5 + np.array([0, 255, 0], np.float32) * 0.5
        save(root / row["path"], encode(drawn.astype(np.uint8)))
    return len(rows)


def rebuild(root, name, label, function, workers):
    groups, waiting = collections.defaultdict(list), 0
    for row in load(root, name):
        if (root / row["path"]).exists():
            continue
        if (root / row["image"]).exists():
            groups[row["image"]].append(row)
        else:
            waiting += 1
    if waiting:
        print(f"{label}: {waiting:,} files skipped, their source images are missing")
    if groups:
        total = sum(map(len, groups.values()))
        print(f"{label}: {total:,} files to draw")
        progress = Progress("files", total)
        with ProcessPoolExecutor(workers) as pool:
            for n in pool.map(function, [(root, image, rows) for image, rows in groups.items()], chunksize=4):
                progress.step(n)


# ---------------------------------------------------------------- main

def expected(root):
    for name in ("objects365_images.jsonl", "egoobjects_images.jsonl"):
        for row in load(root, name):
            yield from ((name.split("_")[0], p) for p in row["paths"] + row.get("mask_paths", []))
    for name in ("objects365_crops.jsonl", "objects365_overlays.jsonl", "egoobjects_overlays.jsonl"):
        yield from ((name.split("_")[0], row["path"]) for row in load(root, name))


def check(root):
    total, missing = collections.Counter(), collections.Counter()
    for source, path in expected(root):
        total[source] += 1
        missing[source] += not (root / path).exists()
    for source in total:
        print(f"{source}: {total[source] - missing[source]:,} of {total[source]:,} files in place")
    return sum(missing.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path, help="folder that contains rebuild/")
    parser.add_argument("--accept-terms", action="store_true", help="you accept the terms of the original datasets")
    parser.add_argument("--egoobjects", metavar="ZIP", help="EgoObjectsV1_images.zip, or its download link")
    parser.add_argument("--objects365", metavar="DIR", help="folder with Objects365 images you already have (optional)")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads and drawing processes (default: 8)")
    parser.add_argument("--check", action="store_true", help="only report what is missing")
    args = parser.parse_args()
    if not (args.root / "rebuild").is_dir():
        parser.error(f"{args.root / 'rebuild'} not found; extract the A2A archives first")
    if args.check:
        sys.exit(1 if check(args.root) else 0)
    if not args.accept_terms:
        sys.exit(TERMS)

    failed = fetch_objects365(args.root, args.workers, args.objects365)
    rebuild(args.root, "objects365_crops.jsonl", "Objects365 crops", make_crops, args.workers)
    rebuild(args.root, "objects365_overlays.jsonl", "Objects365 overlays", make_overlays, args.workers)
    if args.egoobjects:
        failed += fetch_egoobjects(args.root, args.egoobjects)
        rebuild(args.root, "egoobjects_overlays.jsonl", "EgoObjects overlays", make_overlays, args.workers)
    elif load(args.root, "egoobjects_images.jsonl"):
        print("EgoObjects: skipped, give --egoobjects to add it")
    if failed:
        print(f"{len(failed)} image(s) could not be fetched or differ from the version we used: {failed[:5]}")
    sys.exit(1 if check(args.root) else 0)


if __name__ == "__main__":
    main()
