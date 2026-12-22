# -*- coding: utf-8 -*-
"""Estimate cheetah lateral bending (yaw) and axial rotation (roll) amplitudes.

The robot's waist roll is front-trunk vs rear-trunk rotation about the longitudinal
axis, and its waist yaw is front-trunk vs rear-trunk rotation about the vertical axis.
From the triangulated cheetah keypoints we approximate the same two quantities:

  * lateral bending (yaw-like): the transverse-plane angle at the spine marker between
    the spine->neck and spine->tail directions (the sagittal-plane analogue is the
    existing ``spine_flex`` signal);
  * axial rotation (roll-like): the frontal-plane angle between the shoulder girdle
    (r_shoulder - l_shoulder) and the hip girdle (r_hip - l_hip), i.e. how much the
    front girdle rotates about the long axis relative to the rear girdle.

Reports mean / std / peak-to-peak in degrees so the cheetah amplitudes can be compared
with the robot's yaw (0.8 deg) and front/rear roll (10.6 / 6.7 deg FFT amplitude).
"""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def main() -> None:
    d = np.load(r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_3d.npz")
    P = d["positions"].astype(np.float64)  # (T, 20, 3)
    bp = [str(b) for b in d["bodyparts"]]
    idx = {n: i for i, n in enumerate(bp)}
    fps = float(np.asarray(d["fps"]).item())

    def vec(a, b):
        return P[:, idx[a]] - P[:, idx[b]]

    # Sagittal flexion (existing definition) for the clean-segment mask.
    f_sag = vec("neck_base", "spine").copy()
    r_sag = vec("tail_base", "spine").copy()
    f_sag[:, 1] = 0.0
    r_sag[:, 1] = 0.0
    f_sag = unit(f_sag)
    r_sag = unit(r_sag)
    flexion = np.pi - np.arccos(np.clip((f_sag * r_sag).sum(-1), -1.0, 1.0))

    good = (flexion < 0.8) & np.isfinite(flexion)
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
    s0, e0 = max(runs, key=lambda r: r[1] - r[0])

    # Lateral bending (yaw): transverse (x-y) plane angle at the spine marker.
    f_yaw = vec("neck_base", "spine").copy()
    r_yaw = vec("tail_base", "spine").copy()
    f_yaw[:, 2] = 0.0
    r_yaw[:, 2] = 0.0
    f_yaw = unit(f_yaw)
    r_yaw = unit(r_yaw)
    yaw_dot = np.clip((f_yaw * r_yaw).sum(-1), -1.0, 1.0)
    yaw_ang = np.arccos(yaw_dot)
    cross = f_yaw[:, 0] * r_yaw[:, 1] - f_yaw[:, 1] * r_yaw[:, 0]
    # Neck->spine and spine->tail are anti-parallel for a straight trunk, so lateral
    # bending is the deviation from anti-parallel (0 deg = straight), signed by the cross.
    yaw_signed = (np.pi - yaw_ang) * np.sign(cross)

    # Axial rotation (roll): frontal (y-z) plane angle between shoulder and hip girdles.
    sh = vec("r_shoulder", "l_shoulder").copy()
    hp = vec("r_hip", "l_hip").copy()
    sh[:, 0] = 0.0
    hp[:, 0] = 0.0
    sh = unit(sh)
    hp = unit(hp)
    roll_ang = np.arccos(np.clip((sh * hp).sum(-1), -1.0, 1.0))
    sh_lean = np.arcsin(np.clip(sh[:, 2], -1.0, 1.0))
    hp_lean = np.arcsin(np.clip(hp[:, 2], -1.0, 1.0))
    roll_torsion = sh_lean - hp_lean

    def stats(name, x):
        seg = x[s0:e0]
        print(
            f"{name:24s} mean={np.degrees(seg.mean()):7.2f}deg  "
            f"std={np.degrees(seg.std()):7.2f}deg  "
            f"p2p={np.degrees(seg.max() - seg.min()):7.2f}deg  "
            f"n={seg.size}  fps={fps:.0f}"
        )
        return seg

    print(f"clean segment frames {s0}..{e0 - 1} ({(e0 - s0) / fps:.2f} s)")
    stats("sagittal_flexion", flexion)
    stats("lateral_bending_yaw", yaw_signed)
    stats("axial_rotation_roll", roll_ang)
    stats("roll_torsion_front_minus_rear", roll_torsion)

    # Absolute girdle lean (front vs rear) as a second roll reference.
    stats("front_girdle_lean", sh_lean)
    stats("rear_girdle_lean", hp_lean)


if __name__ == "__main__":
    main()
