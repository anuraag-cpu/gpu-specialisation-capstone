#!/usr/bin/env python3
"""Prepare an 8-bit PGM dataset for the CUDA batch processor.

Two modes:

  --from <dir>    Convert every image found under <dir> (jpg/png/bmp/tif/gif/pgm)
                  to 8-bit grayscale PGM. Requires Pillow.
  --synth <N>     Generate N procedural grayscale images with no dependencies
                  beyond the Python standard library. Useful as a guaranteed
                  fallback so the pipeline always has a batch to chew on.

Examples:
  python3 tools/prepare_data.py --from ~/samples --out data/input --max-dim 1024
  python3 tools/prepare_data.py --synth 400 --out data/input --size 128
  python3 tools/prepare_data.py --synth 24  --out data/input --size 2048
"""

import argparse
import math
import os
import random
import sys

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".pgm", ".ppm", ".webp"}

# Precomputed brightness-offset translation tables (C-speed byte mapping).
_TABLES = [bytes(min(255, max(0, v + off - 128)) for v in range(256)) for off in range(256)]


def write_pgm(path, width, height, rows):
    with open(path, "wb") as handle:
        handle.write(("P5\n%d %d\n255\n" % (width, height)).encode("ascii"))
        for row in rows:
            handle.write(row)


def synth_image(width, height, rng):
    """Build one procedural image as a list of per-row bytes objects."""
    period = rng.randint(6, max(7, width // 4))
    phase = rng.random() * math.tau
    stripe_amp = rng.uniform(40.0, 110.0)
    base_level = rng.uniform(70.0, 170.0)

    base = bytearray(width)
    for x in range(width):
        value = base_level + stripe_amp * math.sin(phase + (x / period) * math.tau)
        base[x] = min(255, max(0, int(value)))
    base = bytes(base)

    shear = rng.randint(-3, 3)
    grad_strength = rng.uniform(-50.0, 50.0)

    # A few bright/dark discs give the edge detector something structural to find.
    discs = []
    for _ in range(rng.randint(2, 5)):
        discs.append((
            rng.randint(0, width - 1),
            rng.randint(0, height - 1),
            rng.randint(max(3, width // 20), max(5, width // 5)),
            rng.choice([25, 40, 215, 240]),
        ))

    rows = []
    for y in range(height):
        shift = (y * shear) % width
        row = bytearray(base[shift:] + base[:shift])

        offset = int(128 + grad_strength * (y / float(height) - 0.5) * 2.0)
        row = bytearray(bytes(row).translate(_TABLES[min(255, max(0, offset))]))

        for cx, cy, radius, tone in discs:
            dy = y - cy
            if abs(dy) > radius:
                continue
            half = int(math.sqrt(radius * radius - dy * dy))
            x0 = max(0, cx - half)
            x1 = min(width, cx + half + 1)
            if x1 > x0:
                row[x0:x1] = bytes([tone]) * (x1 - x0)

        rows.append(bytes(row))
    return rows


def do_synth(out_dir, count, size, seed):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    width = height = size
    for i in range(count):
        rows = synth_image(width, height, rng)
        path = os.path.join(out_dir, "synth_%05d.pgm" % i)
        write_pgm(path, width, height, rows)
        if (i + 1) % 50 == 0 or i + 1 == count:
            print("  generated %d/%d" % (i + 1, count))
    print("Wrote %d images (%dx%d) to %s" % (count, width, height, out_dir))


def do_convert(src_dir, out_dir, limit, max_dim):
    try:
        from PIL import Image
    except ImportError:
        sys.exit(
            "Pillow is required for --from.\n"
            "  pip install --user pillow\n"
            "Or fall back to:  python3 tools/prepare_data.py --synth 400 --out " + out_dir
        )

    os.makedirs(out_dir, exist_ok=True)
    candidates = []
    for root, _dirs, files in os.walk(src_dir):
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                candidates.append(os.path.join(root, name))
    candidates.sort()
    if limit > 0:
        candidates = candidates[:limit]
    if not candidates:
        sys.exit("No images found under %s" % src_dir)

    written = 0
    for index, path in enumerate(candidates):
        try:
            with Image.open(path) as img:
                gray = img.convert("L")
                if max_dim > 0 and max(gray.size) > max_dim:
                    scale = max_dim / float(max(gray.size))
                    new_size = (max(1, int(gray.size[0] * scale)),
                                max(1, int(gray.size[1] * scale)))
                    gray = gray.resize(new_size)
                stem = os.path.splitext(os.path.basename(path))[0]
                out_path = os.path.join(out_dir, "%s_%04d.pgm" % (stem, index))
                gray.save(out_path)
                written += 1
        except Exception as exc:  # unreadable or exotic format: skip, keep going
            print("  skipped %s (%s)" % (path, exc))
    print("Converted %d/%d images to %s" % (written, len(candidates), out_dir))


def main():
    parser = argparse.ArgumentParser(description="Prepare a PGM dataset.")
    parser.add_argument("--from", dest="src", help="directory of source images to convert")
    parser.add_argument("--synth", type=int, default=0, help="generate N synthetic images")
    parser.add_argument("--out", default="data/input", help="output directory")
    parser.add_argument("--size", type=int, default=128, help="synthetic image edge length")
    parser.add_argument("--limit", type=int, default=0, help="max images to convert")
    parser.add_argument("--max-dim", type=int, default=0,
                        help="downscale converted images so the long edge is at most this")
    parser.add_argument("--seed", type=int, default=20261202, help="synthetic RNG seed")
    args = parser.parse_args()

    if args.src:
        do_convert(args.src, args.out, args.limit, args.max_dim)
    elif args.synth > 0:
        do_synth(args.out, args.synth, args.size, args.seed)
    else:
        parser.error("choose one of --from <dir> or --synth <N>")


if __name__ == "__main__":
    main()
