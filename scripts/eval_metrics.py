"""Headless evaluation of a trained RoboCat policy.

Runs the deterministic (greedy) policy for a fixed forward-velocity command and
reports quantitative metrics that are comparable across the flexible-waist and
rigid-trunk variants:

  * success rate / fall rate (trunk height never drops below threshold)
  * forward speed tracking error
  * bound-gait purity (front sync, rear sync, anti-phase, trot suppression)
  * waist deviation (flexible variant only)

Run (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/eval_metrics.py --task ... --checkpoint ... --out ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import SceneEntityCfg

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Evaluate a RoboCat policy headlessly.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-Bound")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--num_steps", type=int, default=250, help="Env steps (250 * 0.02 = 5.0 s).")
parser.add_argument("--speed", type=float, default=2.0, help="Forward velocity command [m/s].")
parser.add_argument("--fall_height", type=float, default=0.25, help="Trunk height below which a run is a fall [m].")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\eval_metrics.json")
add_launcher_args(parser)
args_cli = parser.parse_args()

# Resolve configs before launching Kit (config-level imports only).
import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

from robocat_tasks.gaits import bound_gait_components  # noqa: E402


def _as_float(x: torch.Tensor) -> float:
    return float(x.detach().cpu().item())


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=["physics=isaacsim_physx"])
    env_cfg.scene.num_envs = args_cli.num_envs
    # Constant forward command, straight ahead, no yaw tracking.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.speed, args_cli.speed)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False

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
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        robot = env.unwrapped.scene["robot"]
        names = robot.data.joint_names
        has_waist = "front_roll_joint" in names
        waist_idx = (
            [names.index(n) for n in ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint")]
            if has_waist
            else []
        )

        num_envs = env.unwrapped.num_envs
        device = env.unwrapped.device
        fell_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
        counts = torch.zeros(num_envs, device=device)
        speed_err_sum = torch.zeros(num_envs, device=device)
        bound_sum = torch.zeros(num_envs, device=device)
        front_sum = torch.zeros(num_envs, device=device)
        rear_sum = torch.zeros(num_envs, device=device)
        anti_sum = torch.zeros(num_envs, device=device)
        waist_sum = torch.zeros(num_envs, device=device)

        obs = env.get_observations()
        for _step in range(args_cli.num_steps):
            with torch.inference_mode():
                action = policy(obs)
            obs, _, _, _ = env.step(action)

            root_z = robot.data.root_pos_w.torch[:, 2]
            vx = robot.data.root_lin_vel_b.torch[:, 0]
            fell_once |= root_z < args_cli.fall_height
            mask = (~fell_once).float()
            counts += mask

            c = bound_gait_components(env.unwrapped, SceneEntityCfg("robot"))
            speed_err_sum += mask * torch.abs(vx - args_cli.speed)
            bound_sum += mask * c["bound"]
            front_sum += mask * c["front_sync"]
            rear_sum += mask * c["rear_sync"]
            anti_sum += mask * c["anti"]
            if has_waist:
                waist_sum += mask * robot.data.joint_pos.torch[:, waist_idx].abs().sum(dim=-1)

        def mean(x: torch.Tensor) -> float:
            return _as_float(x.sum() / counts.sum().clamp(min=1))

        metrics = {
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint,
            "speed_command": args_cli.speed,
            "num_envs": num_envs,
            "num_steps": args_cli.num_steps,
            "success_rate": _as_float((~fell_once).float().mean()),
            "fall_rate": _as_float(fell_once.float().mean()),
            "speed_tracking_err_mps": mean(speed_err_sum),
            "bound_score": mean(bound_sum),
            "front_sync": mean(front_sum),
            "rear_sync": mean(rear_sum),
            "anti_phase": mean(anti_sum),
        }
        if has_waist:
            metrics["waist_deviation_rad"] = mean(waist_sum) / max(len(waist_idx), 1)

        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"[OK] saved metrics to {out_path}")


if __name__ == "__main__":
    main()
