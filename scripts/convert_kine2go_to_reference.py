"""Convert a Kine2Go motion.npy clip into a compact RoboCat imitation reference.

The discriminator/tracking reference is built in a trunk-local frame so it is
independent of joint-angle conventions: feet positions expressed in the dog's
base frame, plus the base pitch and world-frame base velocity for diagnostics.

Usage (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/convert_kine2go_to_reference.py \
        --input workspace/robocat/mocap/kine2go/ai4_dog_run_02.npy \
        --output workspace/robocat/mocap/ai4_dog_run_02_ref.npz
"""

from __future__ import annotations

import argparse

import numpy as np


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Scalar-first quaternion (w, x, y, z) to rotation matrix (N, 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - z * w)
    out[..., 0, 2] = 2 * (x * z + y * w)
    out[..., 1, 0] = 2 * (x * y + z * w)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - x * w)
    out[..., 2, 0] = 2 * (x * z - y * w)
    out[..., 2, 1] = 2 * (y * z + x * w)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    motion = np.load(args.input)  # (T, 61) float32
    fps = 60
    dt = 1.0 / fps
    T = motion.shape[0]

    # Kine2Go layout (see README / metadata.json):
    #   [0:18]  dofs_position (6 floating base + 12 joints)
    #   [18:36] dofs_velocity
    #   [36:48] feet_pos, world frame, order FL, RL, FR, RR
    #   [48:51] base_pos (world)
    #   [51:55] base_quat scalar-first (w, x, y, z)
    #   [55:58] base_lin_vel (world)
    #   [58:61] base_ang_vel (world)
    feet_w = motion[:, 36:48].reshape(T, 4, 3)  # FL, RL, FR, RR
    base_pos = motion[:, 48:51]
    base_quat = motion[:, 51:55]
    base_lin_vel = motion[:, 55:58]

    # Reorder feet to FL, FR, RL, RR (RoboCat convention).
    feet_w = feet_w[:, [0, 2, 1, 3], :]

    # Trunk-local feet: rotate the world-frame offset (foot - base) into the base frame.
    rot = quat_to_matrix(base_quat)  # world <- base
    rot_inv = np.transpose(rot, (0, 2, 1))  # base <- world
    feet_base = np.einsum("tij,tfj->tfi", rot_inv, feet_w - base_pos[:, None, :])

    # Base pitch about the world Y axis (Z-up, X-forward).
    pitch = np.arcsin(np.clip(-rot[:, 2, 0], -1.0, 1.0))

    # Flight mask: all four feet above the ground (world-frame z), the only faithful
    # flight signal because trunk-relative foot height is unchanged during a ballistic hop.
    ref_flight = (feet_w[:, :, 2] > 0.03).all(axis=1).astype(np.float32)

    # Raw joint space (12) for diagnostics; keep the Kine2Go order.
    dof_pos = motion[:, 6:18]
    dof_vel = motion[:, 24:36]

    np.savez(
        args.output,
        fps=np.asarray(fps),
        frame_times=dt * np.arange(T, dtype=np.float32),
        feet_base=feet_base.astype(np.float32),
        base_pitch=pitch.astype(np.float32),
        base_lin_vel=base_lin_vel.astype(np.float32),
        ref_flight=ref_flight,
        dof_pos=dof_pos.astype(np.float32),
        dof_vel=dof_vel.astype(np.float32),
        foot_names=np.array(["FL_foot", "FR_foot", "RL_foot", "RR_foot"]),
    )

    # Quick sanity summary.
    contact = (feet_w[:, :, 2] <= 0.03).mean(axis=0)
    flight = (feet_w[:, :, 2] > 0.03).all(axis=1).mean()
    print(f"frames={T}  duration={T * dt:.2f}s")
    print(f"flight_frac={flight:.2f}  foot_contact_duty={np.round(contact, 3)}")
    print(f"base_pitch range={np.degrees(pitch.min()):.1f}..{np.degrees(pitch.max()):.1f} deg")
    print(f"base_lin_vel mean={np.linalg.norm(base_lin_vel[:, :2], axis=1).mean():.2f} m/s")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
