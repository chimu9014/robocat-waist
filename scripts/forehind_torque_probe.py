"""Headless gait classification + waist instrumentation for a RoboCat policy.

For each fixed forward-velocity command this runs the deterministic policy and
reports, alongside speed/fall metrics, the quantities the speed/bound reports so
far did not capture:

  * per-foot duty factor (fraction of time in contact)
  * flight-phase fraction (fraction of time all four feet are airborne at once)
  * gait synchrony (front sync, rear sync, anti-phase, bound)
  * per-waist-joint position / velocity / torque / mechanical power
  * pitch oscillation frequency and stride frequency (from foot-contact edges)

Run (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/gait_probe.py --checkpoint ... --task ...
"""

from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import torch

# Make Isaac Sim's Omni OpenUSD runtime win over usd-exchange's. The usd-exchange pxr
# package prepends usd_exchange.libs to PATH / PXR_USD_WINDOWS_DLL_PATH, which shadows
# omni.usd.libs and breaks omni.usd.get_context when Kit starts. Pinning both paths to
# omni.usd.libs/bin (and importing pxr from the omni.usd.libs build) fixes that.
_SP = r"D:\IsaacLabRL\env\isaaclab\.venv\Lib\site-packages"
_OMNI_USD_BIN = os.path.join(_SP, "isaacsim", "extscache", "omni.usd.libs-1.0.3+187cf21b.wx64.r.cp312", "bin")
os.environ["PATH"] = _OMNI_USD_BIN + os.pathsep + os.environ.get("PATH", "")
os.environ["PXR_USD_WINDOWS_DLL_PATH"] = _OMNI_USD_BIN
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_OMNI_USD_BIN)

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Classify gait and instrument the waist of a RoboCat policy.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-Implicit")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--num_steps", type=int, default=250, help="Env steps (250 * 0.02 = 5.0 s).")
parser.add_argument("--skip", type=int, default=50, help="Transient steps to ignore (50 = 1.0 s).")
parser.add_argument("--fall_height", type=float, default=0.08)
parser.add_argument("--contact_threshold", type=float, default=1.0, help="Contact force threshold [N].")
parser.add_argument("--speeds", type=str, default="8.4")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\gait_probe.json")
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from robocat_tasks.gaits import bound_gait_components  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402

WAIST = ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint")
DT = 0.02


def _f(x: torch.Tensor) -> float:
    return float(x.detach().cpu().item())


def _zero_crossing_freq(signal: torch.Tensor) -> float:
    """Dominant frequency [Hz] of a real signal via zero crossings of the mean-subtracted signal."""
    s = signal - signal.mean()
    n = s.numel()
    if n < 4:
        return 0.0
    crossings = int(((s[:-1] * s[1:]) < 0).sum().item())
    return crossings / 2.0 / (n * DT)


def _rising_edge_freq(binary: torch.Tensor) -> float:
    """Frequency [Hz] of the rising (contact) edges of a binary signal."""
    b = binary.float()
    n = b.numel()
    if n < 4:
        return 0.0
    edges = int((b[1:] > b[:-1]).sum().item())
    return edges / (n * DT)


def main() -> None:
    speeds = [float(s) for s in args_cli.speeds.split(",") if s.strip()]
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=["physics=isaacsim_physx"]
    )
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    with launch_simulation(cfg=env_cfg, launcher_args=args_cli):
        import gymnasium as gym  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import (  # noqa: PLC0415
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        robot = env.unwrapped.scene["robot"]
        contact = env.unwrapped.scene.sensors["contact_forces"]
        foot_ids, foot_names = contact.find_sensors(".*_foot", preserve_order=True)
        fl_pos = foot_names.index("FL_foot")

        names = robot.data.joint_names
        has_waist = "front_roll_joint" in names
        waist_idx = [names.index(n) for n in WAIST] if has_waist else []
        pitch_idx = names.index("waist_pitch_joint") if has_waist else None
        thigh_idx = [names.index(n) for n in ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")]
        leg_names = [n for n in names if n not in WAIST]
        leg_joint_names = [
            n for n in names
            if (n.startswith("FL_") or n.startswith("FR_") or n.startswith("RL_") or n.startswith("RR_"))
            and ("_hip_joint" in n or "_thigh_joint" in n or "_calf_joint" in n)
        ]
        front_leg_names = [n for n in leg_joint_names if n.startswith("FL_") or n.startswith("FR_")]
        rear_leg_names = [n for n in leg_joint_names if n.startswith("RL_") or n.startswith("RR_")]
        leg_idx = [names.index(n) for n in leg_joint_names]
        front_leg_idx = [leg_joint_names.index(n) for n in front_leg_names]
        rear_leg_idx = [leg_joint_names.index(n) for n in rear_leg_names]

        num_envs = env.unwrapped.num_envs
        device = env.unwrapped.device
        cmd = env.unwrapped.command_manager.get_command("base_velocity")
        threshold = args_cli.contact_threshold

        results = []
        for speed in speeds:
            obs, _ = env.reset()
            fell_once = torch.zeros(num_envs, dtype=torch.bool, device=device)

            counts = torch.zeros(num_envs, device=device)
            vx_sum = torch.zeros(num_envs, device=device)
            flight_sum = torch.zeros(num_envs, device=device)
            pitch_sq_sum = torch.zeros(num_envs, device=device) if has_waist else None
            duty_sum = torch.zeros(num_envs, len(foot_ids), device=device)
            front_sum = torch.zeros(num_envs, device=device)
            rear_sum = torch.zeros(num_envs, device=device)
            anti_sum = torch.zeros(num_envs, device=device)
            bound_sum = torch.zeros(num_envs, device=device)
            lead_hind_sum = torch.zeros(num_envs, device=device)
            lead_fore_sum = torch.zeros(num_envs, device=device)

            pos_abs_sum = torch.zeros(num_envs, len(waist_idx), device=device)
            vel_abs_sum = torch.zeros(num_envs, len(waist_idx), device=device)
            tau_abs_sum = torch.zeros(num_envs, len(waist_idx), device=device)
            tau_sq_sum = torch.zeros(num_envs, len(waist_idx), device=device)
            pow_abs_sum = torch.zeros(num_envs, len(waist_idx), device=device)
            total_power_sum = torch.zeros(num_envs, device=device)
            leg_tau_abs_sum = torch.zeros(num_envs, len(leg_idx), device=device)
            leg_pow_abs_sum = torch.zeros(num_envs, len(leg_idx), device=device)
            pos_max = torch.zeros(len(waist_idx), device=device)
            vel_max = torch.zeros(len(waist_idx), device=device)
            tau_max = torch.zeros(len(waist_idx), device=device)
            pow_max = torch.zeros(len(waist_idx), device=device)
            all_vel_max = torch.zeros(len(names), device=device)
            all_tau_max = torch.zeros(len(names), device=device)
            all_pos_max = torch.full((len(names),), -float("inf"), device=device)
            all_pos_min = torch.full((len(names),), float("inf"), device=device)

            pitch_hist = torch.zeros(args_cli.num_steps, num_envs, device=device) if has_waist else None
            fl_contact_hist = torch.zeros(args_cli.num_steps, num_envs, device=device)

            for step in range(args_cli.num_steps):
                cmd[:] = torch.tensor([speed, 0.0, 0.0], device=device)
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, _, _ = env.step(action)

                root_z = robot.data.root_pos_w.torch[:, 2]
                fell_once |= root_z < args_cli.fall_height

                net = torch.norm(contact.data.net_forces_w, dim=-1)  # (N, num_sensors)
                foot_contact = net[:, foot_ids] > threshold  # (N, 4)
                if has_waist:
                    pitch_hist[step] = robot.data.joint_pos.torch[:, pitch_idx]
                fl_contact_hist[step] = foot_contact[:, fl_pos].float()

                if step >= args_cli.skip:
                    alive = (~fell_once).float()
                    counts += alive
                    vx = robot.data.root_lin_vel_b.torch[:, 0]
                    vx_sum += alive * vx

                    all_air = (~foot_contact).all(dim=-1).float()
                    flight_sum += alive * all_air
                    duty_sum += alive[:, None] * foot_contact.float()
                    if has_waist:
                        pitch_sq_sum += alive * robot.data.joint_pos.torch[:, pitch_idx].square()

                    c = bound_gait_components(env.unwrapped, SceneEntityCfg("robot"))
                    front_sum += alive * c["front_sync"]
                    rear_sum += alive * c["rear_sync"]
                    anti_sum += alive * c["anti"]
                    bound_sum += alive * c["bound"]

                    d = robot.data.joint_pos.torch[:, thigh_idx] - robot.data.default_joint_pos.torch[:, thigh_idx]
                    lead_hind_sum += alive * (d[:, 3] - d[:, 2])  # RR - RL
                    lead_fore_sum += alive * (d[:, 0] - d[:, 1])  # FL - FR

                    total_power_sum += alive * (
                        robot.data.applied_torque.torch.abs() * robot.data.joint_vel.torch.abs()
                    ).sum(dim=-1)
                    tau_leg = robot.data.applied_torque.torch[:, leg_idx]
                    vel_leg = robot.data.joint_vel.torch[:, leg_idx]
                    leg_a = alive[:, None]
                    leg_tau_abs_sum += leg_a * tau_leg.abs()
                    leg_pow_abs_sum += leg_a * (tau_leg * vel_leg).abs()
                    all_vel_max = torch.maximum(
                        all_vel_max, (alive[:, None] * robot.data.joint_vel.torch.abs()).amax(dim=0)
                    )
                    all_tau_max = torch.maximum(
                        all_tau_max, (alive[:, None] * robot.data.applied_torque.torch.abs()).amax(dim=0)
                    )
                    pos_all = robot.data.joint_pos.torch
                    all_pos_max = torch.maximum(
                        all_pos_max, torch.where(alive[:, None] > 0, pos_all, torch.full_like(pos_all, -float("inf"))).amax(dim=0)
                    )
                    all_pos_min = torch.minimum(
                        all_pos_min, torch.where(alive[:, None] > 0, pos_all, torch.full_like(pos_all, float("inf"))).amin(dim=0)
                    )
                    if has_waist:
                        tau = robot.data.applied_torque.torch[:, waist_idx]
                        pos = robot.data.joint_pos.torch[:, waist_idx]
                        vel = robot.data.joint_vel.torch[:, waist_idx]
                        a = alive[:, None]
                        pos_abs_sum += a * pos.abs()
                        vel_abs_sum += a * vel.abs()
                        tau_abs_sum += a * tau.abs()
                        tau_sq_sum += a * tau.square()
                        power = (tau * vel).abs()
                        pow_abs_sum += a * power
                        pos_max = torch.maximum(pos_max, (a * pos.abs()).amax(dim=0))
                        vel_max = torch.maximum(vel_max, (a * vel.abs()).amax(dim=0))
                        tau_max = torch.maximum(tau_max, (a * tau.abs()).amax(dim=0))
                        pow_max = torch.maximum(pow_max, (a * power).amax(dim=0))

            denom = counts.sum().clamp(min=1.0)
            achieved = _f(vx_sum.sum() / denom)
            fall_rate = _f(fell_once.float().mean())
            total_mech_power = _f(total_power_sum.sum() / denom)
            # Mechanical cost of transport (dimensionless): total |tau*omega| / (m g v).
            # Total robot mass is ~16 kg (Go2 legs + split trunk + waist links).
            cot = total_mech_power / (16.0 * 9.81 * max(achieved, 0.01))

            # Frequencies over the settled window of environments that never fell.
            never_fell = (~fell_once).nonzero(as_tuple=False).flatten()
            pitch_freq = stride_freq = 0.0
            if never_fell.numel() > 0:
                window = slice(args_cli.skip, args_cli.num_steps)
                if has_waist:
                    pitch_freqs = torch.tensor(
                        [_zero_crossing_freq(pitch_hist[window, e]) for e in never_fell.tolist()], device="cpu"
                    )
                    pitch_freq = round(_f(pitch_freqs.mean()), 3)
                stride_freqs = torch.tensor(
                    [_rising_edge_freq(fl_contact_hist[window, e]) for e in never_fell.tolist()], device="cpu"
                )
                stride_freq = round(_f(stride_freqs.mean()), 3)

            duty = duty_sum / counts[:, None].clamp(min=1.0)  # (N, 4), per-env duty
            duty_mean = duty.sum(dim=0) / (counts > 0).sum().clamp(min=1)

            waist = {}
            if has_waist:
                for k, name in enumerate(WAIST):
                    waist[name] = {
                        "mean_abs_pos_rad": round(_f(pos_abs_sum[:, k].sum() / denom), 4),
                        "max_abs_pos_rad": round(_f(pos_max[k]), 4),
                        "mean_abs_vel_rad_s": round(_f(vel_abs_sum[:, k].sum() / denom), 4),
                        "max_abs_vel_rad_s": round(_f(vel_max[k]), 4),
                        "mean_abs_torque_Nm": round(_f(tau_abs_sum[:, k].sum() / denom), 3),
                        "rms_torque_Nm": round(_f((tau_sq_sum[:, k].sum() / denom).sqrt()), 3),
                        "max_abs_torque_Nm": round(_f(tau_max[k]), 3),
                        "mean_abs_power_W": round(_f(pow_abs_sum[:, k].sum() / denom), 3),
                        "max_abs_power_W": round(_f(pow_max[k]), 3),
                    }

            row = {
                "command_speed": speed,
                "achieved_speed": round(achieved, 3),
                "fall_rate": round(fall_rate, 4),
                "total_mech_power_W": round(total_mech_power, 2),
                "cot": round(cot, 4),
                "flight_fraction": round(_f(flight_sum.sum() / denom), 4),
                "duty_factor": {name: round(_f(duty_mean[i]), 4) for i, name in enumerate(foot_names)},
                "bound_score": round(_f(bound_sum.sum() / denom), 3),
                "front_sync": round(_f(front_sum.sum() / denom), 3),
                "rear_sync": round(_f(rear_sum.sum() / denom), 3),
                "anti_phase": round(_f(anti_sum.sum() / denom), 3),
                "lead_hind": round(_f(lead_hind_sum.sum() / denom), 4),
                "lead_fore": round(_f(lead_fore_sum.sum() / denom), 4),
                "pitch_rms_rad": round(_f((pitch_sq_sum.sum() / denom).sqrt()), 4) if has_waist else None,
                "pitch_freq_hz": pitch_freq,
                "stride_freq_hz": stride_freq,
                "waist": waist,
                "leg_joints": {
                    name: {
                        "max_abs_vel_rad_s": round(_f(all_vel_max[names.index(name)]), 2),
                        "max_abs_torque_Nm": round(_f(all_tau_max[names.index(name)]), 2),
                        "pos_max_rad": round(_f(all_pos_max[names.index(name)]), 3),
                        "pos_min_rad": round(_f(all_pos_min[names.index(name)]), 3),
                        "mean_abs_torque_Nm": round(_f(leg_tau_abs_sum[:, leg_joint_names.index(name)].sum() / denom), 3),
                        "mean_abs_power_W": round(_f(leg_pow_abs_sum[:, leg_joint_names.index(name)].sum() / denom), 3),
                    }
                    for name in leg_joint_names
                },
                "front_leg": {
                    "mean_abs_torque_Nm": round(_f(leg_tau_abs_sum[:, front_leg_idx].sum() / denom), 3),
                    "mean_abs_power_W": round(_f(leg_pow_abs_sum[:, front_leg_idx].sum() / denom), 3),
                },
                "rear_leg": {
                    "mean_abs_torque_Nm": round(_f(leg_tau_abs_sum[:, rear_leg_idx].sum() / denom), 3),
                    "mean_abs_power_W": round(_f(leg_pow_abs_sum[:, rear_leg_idx].sum() / denom), 3),
                },
            }
            results.append(row)
            print(
                f"cmd={speed:>4.1f} -> v={achieved:>5.2f} fall={fall_rate:>6.1%} "
                f"flight={row['flight_fraction']:>6.2f} pitch_f={pitch_freq:>4.2f}Hz stride_f={stride_freq:>4.2f}Hz"
            )

        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"task": args_cli.task, "checkpoint": args_cli.checkpoint, "results": results}
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"[OK] saved gait probe to {out_path}")

if __name__ == "__main__":
    main()
