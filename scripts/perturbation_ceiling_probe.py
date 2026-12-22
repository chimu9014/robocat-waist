# -*- coding: utf-8 -*-
"""Ceiling perturbation robustness probe (correct physics path).

Uses the same env setup as gait_probe.py (parse_env_cfg with ``physics=isaacsim_physx``,
launch_simulation(cfg=env_cfg), ManagerBasedRLEnv) and forces the velocity command every
step, so the measured baseline matches the topspeed ceiling table. Adds mass and lateral
impulse perturbations on top.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Ceiling perturbation robustness probe (correct physics).")
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--mode", required=True, choices=["mass", "impulse"])
parser.add_argument("--speed", type=float, required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--step_at", type=int, default=100)
parser.add_argument("--fall_height", type=float, default=0.25)
parser.add_argument("--mass_scale", type=float, default=1.0)
parser.add_argument("--impulse_vy", type=float, default=1.0)
parser.add_argument("--out", required=True)
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def main() -> None:
    # Register USD DLL directories before the Kit app imports omni.usd, whose _usd.pyd
    # links against the OpenUSD C++ libraries shipped in usd_exchange.libs. Python 3.8+
    # no longer searches PATH for DLLs, so these must be added via os.add_dll_directory.
    site_packages = r"D:\IsaacLabRL\env\isaaclab\.venv\Lib\site-packages"
    for _d in sorted(glob.glob(os.path.join(site_packages, "*.libs"))):
        if os.path.isdir(_d) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(_d)
            except OSError:
                pass
    # Register the Kit SDK root (carb.dll, etc.) and every extension bin directory.
    _kit_root = os.path.join(site_packages, "isaacsim", "kit")
    if os.path.isdir(_kit_root) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_kit_root)
    _extscache = os.path.join(site_packages, "isaacsim", "extscache")
    for _d in sorted(glob.glob(os.path.join(_extscache, "*", "bin"))):
        if os.path.isdir(_d) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(_d)
            except OSError:
                pass

    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=["physics=isaacsim_physx"]
    )
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.speed, args_cli.speed)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False
    if args_cli.mode == "mass":
        env_cfg.events.add_base_mass.params["mass_distribution_params"] = (args_cli.mass_scale, args_cli.mass_scale)
        env_cfg.events.add_base_mass.params["distribution"] = "uniform"

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    with launch_simulation(cfg=env_cfg, launcher_args=args_cli):
        from isaaclab.envs import ManagerBasedRLEnv  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import (  # noqa: PLC0415
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        cmd = ue.command_manager.get_command("base_velocity")
        device = ue.device
        num_envs = ue.num_envs

        obs, _ = env.reset()
        fell_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
        counts = torch.zeros(num_envs, device=device)
        vx_sum = torch.zeros(num_envs, device=device)
        recovered = torch.zeros(num_envs, dtype=torch.bool, device=device)
        post_start = args_cli.step_at if args_cli.mode == "impulse" else args_cli.skip

        for step in range(args_cli.num_steps):
            cmd[:] = torch.tensor([args_cli.speed, 0.0, 0.0], device=device)
            with torch.inference_mode():
                action = policy(obs)
            if args_cli.mode == "impulse" and step == args_cli.step_at:
                vel_w = robot.data.root_vel_w.torch.clone()
                vel_w[:, 1] += args_cli.impulse_vy
                robot.write_root_velocity_to_sim(root_velocity=vel_w)
            obs, _, _, _ = env.step(action)
            root_z = robot.data.root_pos_w.torch[:, 2]
            fell_once |= root_z < args_cli.fall_height
            if step >= post_start:
                alive = (~fell_once).float()
                counts += alive
                vx_sum += alive * robot.data.root_lin_vel_b.torch[:, 0]
                if args_cli.mode == "impulse" and step >= args_cli.step_at:
                    vx = robot.data.root_lin_vel_b.torch[:, 0]
                    recovered |= (~fell_once) & (vx > 0.7 * args_cli.speed)

        achieved = float((vx_sum.sum() / counts.sum().clamp(min=1.0)).cpu().item())
        row = {
            "mode": args_cli.mode,
            "achieved_speed": round(achieved, 3),
            "fall_rate": round(float(fell_once.float().mean().cpu().item()), 4),
        }
        if args_cli.mode == "impulse":
            row["recovered_frac"] = round(float(recovered.float().mean().cpu().item()), 4)
        row.update({"task": args_cli.task, "checkpoint": args_cli.checkpoint})
        print(json.dumps(row, indent=2, ensure_ascii=False))
        env.close()
        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(row, indent=2, ensure_ascii=False))
        print(f"[OK] saved perturbation probe to {out_path}")


if __name__ == "__main__":
    main()
