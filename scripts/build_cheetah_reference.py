"""Extract a clean, retargetable reference from the triangulated cheetah 3D data.

The raw triangulation is polluted at the clip boundaries (spine markers collapse), so we
keep the clean interior, center the spine-flexion signal, and write a reference with:
  - spine_flex (radians): waist-pitch target (relative front/rear trunk pitch)
  - feet positions in a trunk-local frame (for optional foot tracking)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def spine_flexion(P: np.ndarray, bp: list[str]) -> np.ndarray:
    """Spine flexion (rad) = pi - angle between spine->neck and spine->tail in the sagittal plane."""
    idx = {n: i for i, n in enumerate(bp)}
    neck = P[:, idx["neck_base"]]
    spine = P[:, idx["spine"]]
    tail = P[:, idx["tail_base"]]
    f = neck - spine
    r = tail - spine
    f[:, 1] = 0.0
    r[:, 1] = 0.0
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-9
    angle = np.arccos(np.clip((f * r).sum(axis=1), -1.0, 1.0))
    return np.pi - angle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", default=r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_3d.npz")
    parser.add_argument("--out", default=r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_ref.npz")
    parser.add_argument("--fps", type=float, default=120.0)
    args = parser.parse_args()

    d = np.load(args.inp)
    P = d["positions"]  # (T, 20, 3)
    bp = [str(b) for b in d["bodyparts"]]
    flex = spine_flexion(P, bp)

    # Reject boundary collapse: the clean gallop signal stays below ~45 deg; the artifact
    # frames jump to >120 deg when the neck/spine/tail markers nearly coincide.
    good = (flex < 0.8) & np.isfinite(flex)  # < ~46 deg
    # keep the longest contiguous clean run
    runs = []
    start = None
    for i, g in enumerate(good):
        if g and start is None:
            start = i
        elif not g and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(good)))
    start, end = max(runs, key=lambda r: r[1] - r[0])
    print(f"[INFO] clean segment frames {start}..{end-1} ({end-start} frames)")

    flex_clean = flex[start:end]
    flex_centered = flex_clean - np.mean(flex_clean)
    print(f"[INFO] flexion: mean={np.degrees(flex_clean.mean()):.1f}deg, range=[{np.degrees(flex_clean.min()):.1f},{np.degrees(flex_clean.max()):.1f}]deg, std={np.degrees(flex_clean.std()):.1f}deg")

    # feet positions relative to the spine (body-local-ish), for optional foot tracking
    idx = {n: i for i, n in enumerate(bp)}
    spine = P[start:end, idx["spine"]]
    feet_names = ["l_front_ankle", "r_front_ankle", "l_back_ankle", "r_back_ankle"]
    feet = np.stack([P[start:end, idx[n]] - spine for n in feet_names], axis=1)  # (T,4,3)
    # Retarget to RoboCat: flip Y (cheetah +Y = right, RoboCat +Y = left) and scale the
    # foot pattern. X keeps the cheetah's natural stride (1.0x); only Y is flipped and
    # Z is shrunk for the vertical foot clearance.
    feet[:, :, 1] *= -1.0
    feet[:, :, 0] *= 1.0
    feet[:, :, 2] *= 0.8

    np.savez(
        args.out,
        spine_flex=flex_centered.astype(np.float32),
        spine_flex_deg=np.degrees(flex_centered).astype(np.float32),
        feet_base=feet.astype(np.float32),
        foot_names=np.asarray(["FL_foot", "FR_foot", "RL_foot", "RR_foot"]),
        fps=np.asarray(args.fps),
        frame_times=(np.arange(end - start, dtype=np.float32) / args.fps),
    )
    print(f"[INFO] wrote {args.out}")


if __name__ == "__main__":
    main()
