"""Combine two frame sequences into a single side-by-side GIF with labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([xy[0] - 4, xy[1] - 4, xy[0] + w + 4, xy[1] + h + 4], fill=(0, 0, 0, 180))
    draw.text(xy, text, fill=(255, 255, 255), font=font)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--duration", type=int, default=100)
    parser.add_argument("--label_left", default="Flexible")
    parser.add_argument("--label_right", default="Rigid")
    parser.add_argument("--max_frames", type=int, default=None)
    args = parser.parse_args()

    left = sorted(Path(args.left).glob("frame_*.png"))
    right = sorted(Path(args.right).glob("frame_*.png"))
    n = min(len(left), len(right))
    if args.max_frames is not None:
        n = min(n, args.max_frames)

    frames = []
    for i in range(n):
        li = Image.open(left[i]).convert("RGB")
        ri = Image.open(right[i]).convert("RGB")
        h = max(li.height, ri.height)
        canvas = Image.new("RGB", (li.width + ri.width, h))
        canvas.paste(li, (0, 0))
        canvas.paste(ri, (li.width, 0))
        draw = ImageDraw.Draw(canvas)
        _label(draw, (12, 12), args.label_left)
        _label(draw, (li.width + 12, 12), args.label_right)
        frames.append(canvas)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=args.duration, loop=0)
    print(f"[OK] combined {n} frames -> {out}")


if __name__ == "__main__":
    main()
