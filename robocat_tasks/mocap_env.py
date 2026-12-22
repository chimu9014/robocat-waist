"""RoboCat mocap-imitation environment: phase-clock tracking of a dog-run reference.

The reference is a trunk-local, de-meaned foot trajectory extracted from the Kine2Go
``ai4_dog_run_02`` clip. Each environment carries its own phase clock that replays the
reference clip in a loop; the policy is rewarded for matching the reference foot pattern
while still tracking a forward velocity command. The 4-DOF waist stays in the action
space and is not part of the tracking target, so the policy is free to use the spine.
"""

from __future__ import annotations

import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply_inverse


def _load_reference(file: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Load the converted reference and move the numeric arrays onto ``device``."""
    data = np.load(file)
    # Dog format stores base_pitch; cheetah format stores spine_flex (already centered).
    pitch_key = "spine_flex" if "spine_flex" in data else "base_pitch"
    return {
        "times": torch.tensor(
            data["frame_times"] if "frame_times" in data else np.arange(len(data[pitch_key])) / 120.0,
            dtype=torch.float32,
            device=device,
        ),
        "feet_base": torch.tensor(data["feet_base"], dtype=torch.float32, device=device),  # (T, 4, 3)
        "flight": torch.tensor(
            data["ref_flight"] if "ref_flight" in data else np.zeros(len(data[pitch_key])),
            dtype=torch.float32,
            device=device,
        ),  # (T,)
        "pitch": torch.tensor(data[pitch_key], dtype=torch.float32, device=device),  # (T,)
    }


def _sample_feet(ref: dict[str, torch.Tensor], times: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate the reference foot trajectory at ``times`` (seconds)."""
    grid = ref["times"]  # (T,)
    feet = ref["feet_base"]  # (T, 4, 3)
    n = grid.shape[0]
    idx = torch.searchsorted(grid, times)
    idx = torch.clamp(idx, 1, n - 1)
    t0 = grid[idx - 1]
    t1 = grid[idx]
    denom = (t1 - t0).clamp_min(1e-6)
    w = ((times - t0) / denom).clamp(0.0, 1.0)
    f0 = feet[idx - 1]
    f1 = feet[idx]
    return f0 + (f1 - f0) * w[:, None, None]


def _sample_flight(ref: dict[str, torch.Tensor], times: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate the reference flight mask (soft values in [0, 1])."""
    grid = ref["times"]
    sig = ref["flight"]
    n = grid.shape[0]
    idx = torch.searchsorted(grid, times)
    idx = torch.clamp(idx, 1, n - 1)
    t0 = grid[idx - 1]
    t1 = grid[idx]
    w = ((times - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0.0, 1.0)
    return sig[idx - 1] + (sig[idx] - sig[idx - 1]) * w


def _sample_pitch(ref: dict[str, torch.Tensor], times: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate the reference trunk pitch (radians)."""
    grid = ref["times"]
    sig = ref["pitch"]
    n = grid.shape[0]
    idx = torch.searchsorted(grid, times)
    idx = torch.clamp(idx, 1, n - 1)
    t0 = grid[idx - 1]
    t1 = grid[idx]
    w = ((times - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0.0, 1.0)
    return sig[idx - 1] + (sig[idx] - sig[idx - 1]) * w


def _demean_feet(feet: torch.Tensor) -> torch.Tensor:
    """Center the four feet around their per-sample centroid (foot pattern only)."""
    return feet - feet.mean(dim=1, keepdim=True)


def current_feet_root_local(env: ManagerBasedRLEnv) -> torch.Tensor:
    """RoboCat's four foot positions expressed in the root-link frame (N, 4, 3)."""
    robot = env.scene["robot"]
    if not hasattr(env, "_root_idx"):
        env._root_idx = robot.data.body_names.index(env.cfg.reference_body)
        env._foot_idx = [robot.data.body_names.index(name) for name in env.cfg.foot_names]
    foot_pos_w = robot.data.body_pos_w[:, env._foot_idx]  # (N, 4, 3)
    root_pos_w = robot.data.body_pos_w[:, env._root_idx]  # (N, 3)
    root_quat_w = robot.data.body_quat_w[:, env._root_idx]  # (N, 4) xyzw
    offset = foot_pos_w - root_pos_w[:, None, :]
    return quat_apply_inverse(root_quat_w[:, None, :], offset)


def mocap_foot_track(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward matching the reference foot pattern (de-meaned), speed-gated."""
    robot = env.scene["robot"]
    cur = _demean_feet(current_feet_root_local(env))
    ref = _demean_feet(_sample_feet(env._ref, env._ref_time))
    err = (cur - ref).pow(2).sum(dim=-1).mean(dim=-1)  # (N,) mean squared norm over feet
    shape_reward = torch.exp(-err / 0.03)
    fwd = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0, max=3.0) / 3.0
    return shape_reward * fwd


def mocap_flight_track(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward lifting all four feet when (and only when) the reference is airborne.

    The trunk-relative foot trajectory cannot see flight (the trunk and feet hop together),
    so this term reads the world-frame foot clearance directly. At reference flight frames it
    rewards the minimum foot height above the ground, which is a continuous signal that keeps
    a gradient even while all four feet are still planted (unlike a binary contact flag).
    """
    robot = env.scene["robot"]
    if not hasattr(env, "_foot_idx"):
        env._foot_idx = [robot.data.body_names.index(name) for name in env.cfg.foot_names]
    foot_z = robot.data.body_pos_w[:, env._foot_idx, 2]  # (N, 4) world-frame z
    min_z = foot_z.min(dim=-1).values  # (N,) lowest foot, the binding constraint for flight
    ref_flight = _sample_flight(env._ref, env._ref_time)  # (N,) soft mask in [0, 1]
    fwd = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0, max=3.0) / 3.0
    clearance = torch.clamp(min_z / 0.08, 0.0, 1.0)  # 8 cm clearance = full reward
    return ref_flight * clearance * fwd


def mocap_waist_pitch_track(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward the waist pitch for following the dog's spine-driven trunk pitch.

    The Kine2Go rigid-trunk pitch is the dog's spine flexion/extension frozen into a single
    body; for RoboCat it is the waist pitch that should carry this oscillation. The reference
    is sampled at the (time-scaled) replay clock and the reward is speed-gated.
    """
    robot = env.scene["robot"]
    pitch_idx = robot.data.joint_names.index("waist_pitch_joint")
    waist = robot.data.joint_pos.torch[:, pitch_idx]  # (N,)
    ref = _sample_pitch(env._ref, env._ref_time)  # (N,) radians
    err = (waist - env.cfg.waist_pitch_gain * ref).abs()
    tracking = torch.exp(-(err**2) / (0.1**2))  # sigma ~5.7 deg
    fwd = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0, max=3.0) / 3.0
    return tracking * fwd


def mocap_base_pitch_track(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward the rigid trunk's whole-body pitch for following the reference body pitch.

    The flexible mainline tracks cheetah ``spine_flex`` with the waist pitch. A rigid trunk
    has no waist joint, so its equivalent guide is the whole-trunk pitch (``base_pitch``)
    measured from the projected gravity (a robust body-orientation proxy that is already a
    torch tensor on all backends). The reward uses the same exp kernel and the same speed
    gate as ``mocap_waist_pitch_track``.
    """
    robot = env.scene["robot"]
    proj_g = robot.data.projected_gravity_b.torch  # (N, 3) gravity in body frame
    pitch = torch.atan2(proj_g[:, 0], -proj_g[:, 2])  # (N,) world pitch, radians
    ref = _sample_pitch(env._ref, env._ref_time)  # (N,) radians
    err = (pitch - ref).abs()
    tracking = torch.exp(-(err**2) / (0.1**2))  # sigma ~5.7 deg
    fwd = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0, max=3.0) / 3.0
    return tracking * fwd


def flight_pos_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Position-based all-feet-air reward, immune to contact-sensor self-collision pollution.

    The contact sensor reports false contacts when the legs self-collide, which drives the
    stock flight reward to zero even during a real gallop. This term measures the world-frame
    foot clearance directly instead.
    """
    robot = env.scene["robot"]
    if not hasattr(env, "_foot_idx"):
        env._foot_idx = [robot.data.body_names.index(name) for name in env.cfg.foot_names]
    foot_z = robot.data.body_pos_w[:, env._foot_idx, 2]  # (N, 4)
    all_air = (foot_z > 0.06).all(dim=-1).float()  # all four feet clearly above the ground
    fwd = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0, max=3.0) / 3.0
    return all_air * fwd


def rear_extension_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward straightening the rear knees during stance (push-off), speed-gated.

    Uses the contact sensor only on the rear feet (rear-leg self-collision is minimal), and
    rewards the rear calf approaching 0 rad (straight knee) while the foot is planted.
    """
    robot = env.scene["robot"]
    contact = env.scene.sensors["contact_forces"]
    names = robot.data.joint_names
    calf_idx = [names.index(n) for n in ("RL_calf_joint", "RR_calf_joint")]
    foot_ids, foot_names = contact.find_sensors(".*_foot", preserve_order=True)
    rear_idx = [foot_names.index(n) for n in ("RL_foot", "RR_foot")]
    net = torch.norm(contact.data.net_forces_w, dim=-1)  # (N, num_bodies)
    in_contact = net[:, foot_ids][:, rear_idx] > 1.0  # (N, 2)
    calf = robot.data.joint_pos.torch[:, calf_idx]  # (N, 2), negative = bent
    extension = torch.clamp(1.0 - calf.abs() / 1.0, 0.0, 1.0)  # 0 rad = straight = 1.0
    fwd = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0, max=3.0) / 3.0
    return (in_contact.float() * extension).mean(dim=-1) * fwd


def mocap_phase_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Two-dim phase signal: sin/cos of the replay clock (N, 2)."""
    phase = 2.0 * torch.pi * env._ref_time / env._ref_duration
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


def mocap_ref_feet_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Current de-meaned reference foot target as an observation (N, 12)."""
    ref = _demean_feet(_sample_feet(env._ref, env._ref_time))
    return ref.reshape(env.num_envs, -1)


class RoboCatMocapEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with a per-env replay clock for the dog-run reference."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        # The observation/reward managers sample output dims while the base env is still
        # constructing, so the replay clock must exist before ``super().__init__`` runs.
        self._ref = _load_reference(cfg.mocap_reference_file, cfg.sim.device)
        self._ref_duration = float(self._ref["times"][-1].item())
        self._ref_time = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device)
        super().__init__(cfg, render_mode, **kwargs)

    def step(self, action: torch.Tensor):
        self._ref_time = torch.remainder(
            self._ref_time + self.step_dt * self.cfg.mocap_time_scale, self._ref_duration
        )
        return super().step(action)

    def _reset_idx(self, env_ids: torch.Tensor | slice):
        super()._reset_idx(env_ids)
        if isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
        if ids.numel() > 0:
            self._ref_time[ids] = torch.rand(ids.numel(), device=self.device) * self._ref_duration
