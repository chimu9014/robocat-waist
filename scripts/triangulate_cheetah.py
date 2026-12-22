"""Triangulate AcinoSet cheetah 2D keypoints into 3D marker trajectories.

Loads the SBA camera calibration (6_cam_scene_sba.json) and the per-camera FTE CSV
keypoints, then runs linear multi-view triangulation (DLT) per frame per bodypart.

Run (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/triangulate_cheetah.py \
        --dir workspace/robocat/mocap/acinoset \
        --out workspace/robocat/mocap/cheetah_3d.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


BODYPARTS = [
    "nose", "r_eye", "l_eye", "neck_base", "spine", "tail_base", "tail1", "tail2",
    "r_shoulder", "r_front_knee", "r_front_ankle",
    "l_shoulder", "l_front_knee", "l_front_ankle",
    "r_hip", "r_back_knee", "r_back_ankle",
    "l_hip", "l_back_knee", "l_back_ankle",
]


def load_cameras(path: Path) -> list[np.ndarray]:
    """Return a list of 3x4 projection matrices P = K [R | t]."""
    scene = json.loads(path.read_text())
    ps = []
    for cam in scene["cameras"]:
        k = np.asarray(cam["k"], dtype=np.float64)
        r = np.asarray(cam["r"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3, 1)
        ps.append(k @ np.hstack([r, t]))
    return ps


def load_csv(path: Path) -> np.ndarray:
    """Return a (frames, 20, 2) array of x/y keypoints (NaN for missing)."""
    rows = []
    with path.open() as f:
        next(f)  # bodyparts
        next(f)  # coords
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 61:
                continue
            frame = int(parts[0])
            vals = []
            for i in range(20):
                x = parts[1 + 3 * i]
                y = parts[2 + 3 * i]
                vals.append([float(x) if x else np.nan, float(y) if y else np.nan])
            rows.append((frame, vals))
    # align by frame index, assume contiguous
    rows.sort(key=lambda r: r[0])
    return np.asarray([r[1] for r in rows], dtype=np.float64)


def triangulate(ps: list[np.ndarray], obs: np.ndarray) -> np.ndarray:
    """Triangulate one point from (n, 2) observations using DLT."""
    valid = ~np.isnan(obs[:, 0])
    obs = obs[valid]
    used = [p for p, v in zip(ps, valid) if v]
    if len(used) < 2:
        return np.full(3, np.nan)
    a = []
    for p, (x, y) in zip(used, obs):
        a.append(x * p[2] - p[0])
        a.append(y * p[2] - p[1])
    a = np.asarray(a)
    _, _, vt = np.linalg.svd(a)
    x = vt[-1]
    return x[:3] / x[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=r"D:\IsaacLabRL\workspace\robocat\mocap\acinoset")
    parser.add_argument("--out", default=r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_3d.npz")
    args = parser.parse_args()

    root = Path(args.dir)
    ps = load_cameras(root / "6_cam_scene_sba.json")
    print(f"[INFO] cameras: {len(ps)}")

    cams = [load_csv(root / f"cam{i}_fte.csv") for i in range(1, 7)]
    n = min(c.shape[0] for c in cams)
    print(f"[INFO] frames: {n}")

    # triangulate per frame per bodypart
    T = n
    pts3d = np.full((T, 20, 3), np.nan, dtype=np.float64)
    for t in range(T):
        for b in range(20):
            obs = np.stack([c[t, b] for c in cams], axis=0)  # (6, 2)
            pts3d[t, b] = triangulate(ps, obs)

    np.savez(
        args.out,
        positions=pts3d.astype(np.float32),
        bodyparts=np.asarray(BODYPARTS),
        fps=np.asarray(120.0),  # high-speed video; adjust if the source fps differs
    )

    print(f"[INFO] wrote {args.out}")
    print(f"[INFO] spine z range: {np.nanmin(pts3d[:, 4, 2]):.3f} .. {np.nanmax(pts3d[:, 4, 2]):.3f}")
    print(f"[INFO] neck_base z range: {np.nanmin(pts3d[:, 3, 2]):.3f} .. {np.nanmax(pts3d[:, 3, 2]):.3f}")


if __name__ == "__main__":
    main()
