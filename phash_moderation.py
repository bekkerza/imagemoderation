#!/usr/bin/env python3
"""
Image moderation PoC using perceptual hashing (pHash).

Workflow:
  1. `build` — hash every image in a folder of known-blocked images and
               store the hashes to a JSON file on disk.
  2. `check` — hash an incoming image and compare to the stored hashes
               using Hamming distance; flag if any are within threshold.

Install:
    pip install Pillow imagehash

Usage:
    python phash_moderation.py build ./blocked_images -o blocklist.json
    python phash_moderation.py check ./incoming.jpg -d blocklist.json -t 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import imagehash
from PIL import Image


# ---------- Tunables ----------

# 8 -> 64-bit hash (default). Larger = more discriminating but slower and
# the hash file grows. 16 -> 256-bit is a good upgrade if you have lots of
# near-duplicates and need to crank threshold down without losing recall.
HASH_SIZE = 8

# Max Hamming distance to count as a match.
#   0     = identical hash (already robust to resize / mild JPEG)
#   1-5   = near-identical (heavier recompression, slight crop, watermark)
#   6-10  = visually similar (meaningful edits, color shifts)
#   >10   = false positives become common at 64-bit hash size
DEFAULT_THRESHOLD = 8

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}


# ---------- Core ----------

def compute_phash(path: Path) -> imagehash.ImageHash:
    """Compute the perceptual hash of an image on disk."""
    with Image.open(path) as img:
        return imagehash.phash(img, hash_size=HASH_SIZE)


def build_db(blocklist_dir: Path, db_path: Path) -> None:
    """Hash every image in `blocklist_dir` and write a JSON hash database."""
    entries = []
    for p in sorted(blocklist_dir.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            h = compute_phash(p)
        except Exception as e:
            print(f"  ! skip {p.name}: {e}", file=sys.stderr)
            continue
        entries.append({
            "file": str(p.relative_to(blocklist_dir)),
            "phash": str(h),
        })
        print(f"  + {p.name}  {h}")

    db_path.write_text(json.dumps(
        {"hash_size": HASH_SIZE, "entries": entries},
        indent=2,
    ))
    print(f"\nWrote {len(entries)} hashes to {db_path}")


def load_db(db_path: Path) -> list[tuple[str, imagehash.ImageHash]]:
    """Load the hash database into memory as (filename, ImageHash) pairs."""
    raw = json.loads(db_path.read_text())
    if raw.get("hash_size", HASH_SIZE) != HASH_SIZE:
        print(
            f"WARNING: db built with hash_size={raw['hash_size']} "
            f"but runtime is {HASH_SIZE}. Distances will be wrong.",
            file=sys.stderr,
        )
    return [(e["file"], imagehash.hex_to_hash(e["phash"])) for e in raw["entries"]]


def check_image(
    image_path: Path,
    db: list[tuple[str, imagehash.ImageHash]],
    threshold: int,
) -> tuple[imagehash.ImageHash, list[tuple[str, int]]]:
    """Return (hash_of_image, [(blocked_file, hamming_distance), ...])."""
    target = compute_phash(image_path)

    # Linear scan. Fine up to ~100k entries on a laptop. For larger sets
    # swap in a BK-tree (pybktree) for sub-linear lookup.
    matches = []
    for name, h in db:
        dist = target - h  # imagehash overloads __sub__ to Hamming distance
        if dist <= threshold:
            matches.append((name, dist))
    matches.sort(key=lambda x: x[1])
    return target, matches


# ---------- CLI ----------

def cmd_build(args: argparse.Namespace) -> int:
    if not args.blocklist_dir.is_dir():
        print(f"Not a directory: {args.blocklist_dir}", file=sys.stderr)
        return 2
    build_db(args.blocklist_dir, args.out)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    if not args.db.is_file():
        print(f"Hash db not found: {args.db}", file=sys.stderr)
        return 2
    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2

    db = load_db(args.db)
    t0 = time.perf_counter()
    target, matches = check_image(args.image, db, args.threshold)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Target pHash: {target}")
    print(f"Scanned {len(db)} entries in {elapsed_ms:.1f} ms")

    if matches:
        print(f"BLOCKED — {len(matches)} match(es) within distance {args.threshold}:")
        for name, dist in matches:
            print(f"  d={dist:<3}  {name}")
        return 1

    print(f"OK — no matches within distance {args.threshold}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Perceptual-hash image moderation PoC")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build the blocklist hash database")
    b.add_argument("blocklist_dir", type=Path, help="Folder of known-blocked images")
    b.add_argument("-o", "--out", type=Path, default=Path("blocklist.json"))
    b.set_defaults(func=cmd_build)

    c = sub.add_parser("check", help="Check an image against the blocklist")
    c.add_argument("image", type=Path)
    c.add_argument("-d", "--db", type=Path, default=Path("blocklist.json"))
    c.add_argument("-t", "--threshold", type=int, default=DEFAULT_THRESHOLD,
                   help=f"Max Hamming distance (default {DEFAULT_THRESHOLD})")
    c.set_defaults(func=cmd_check)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
