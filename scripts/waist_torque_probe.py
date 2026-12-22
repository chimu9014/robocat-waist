"""Probe the actual applied torques on the four waist joints during a run.

This tells us whether the waist actuators are saturating against their 70 N·m
effort limit (i.e. whether the waist is torque-limited) or operating comfortably
below it. Mean/max torque and the saturation fraction are reported per joint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Probe waist actuator torques.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-Bound")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--fall_height", type=float, default=0.25)
parser.add_argument("--effort_limit", type=float, default=70.0)
parser.add_argument("--speeds", type=str, default="2.0,2.5,3.0,3.5")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\waist_torque_probe.json")
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

WAIST = ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint")


def main() -> None:
    speeds = [float(s) for s in args_cli.speeds.split(",") if s.strip()]
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=["physics=isaacsim_physx"])
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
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
        waist_idx = [names.index(n) for n in WAIST]
        device = env.unwrapped.device
        cmd = env.unwrapped.command_manager.get_command("base_velocity")
        n_waist = len(waist_idx)

        results = []
        for speed in speeds:
            obs, _ = env.reset()
            fell_once = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
            abs_sum = torch.zeros(n_waist, device=device)
            count = torch.zeros((), device=device)
            sat_count = torch.zeros(n_waist, device=device)
            running_max = torch.zeros(n_waist, device=device)
            pos_abs_sum = torch.zeros(n_waist, device=device)

            for step in range(args_cli.num_steps):
                cmd[:] = torch.tensor([speed, 0.0, 0.0], device=device)
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, _, _ = env.step(action)

                root_z = robot.data.root_pos_w.torch[:, 2]
                fell_once |= root_z < args_cli.fall_height
                if step >= args_cli.skip:
                    alive = (~fell_once).float()  # (N,)
                    tau = robot.data.applied_torque.torch[:, waist_idx]  # (N, 4)
                    pos = robot.data.joint_pos.torch[:, waist_idx]  # (N, 4)
                    abs_tau = tau.abs()
                    abs_sum += (alive[:, None] * abs_tau).sum(dim=0)
                    pos_abs_sum += (alive[:, None] * pos.abs()).sum(dim=0)
                    running_max = torch.maximum(running_max, (alive[:, None] * abs_tau).amax(dim=0))
                    sat_count += ((alive[:, None] * (abs_tau > 0.95 * args_cli.effort_limit)).sum(dim=0))
                    count += alive.sum()

            denom = count.clamp(min=1.0)
            rows = {}
            for k, name in enumerate(WAIST):
                rows[name] = {
                    "mean_abs_torque_Nm": round((abs_sum[k] / denom).item(), 2),
                    "max_abs_torque_Nm": round(running_max[k].item(), 2),
                    "sat_frac_above_66.5Nm": round((sat_count[k] / denom).item(), 4),
                    "mean_abs_pos_rad": round((pos_abs_sum[k] / denom).item(), 4),
                }
            results.append({"command_speed": speed, "fall_rate": round(fell_once.float().mean().item(), 4), "joints": rows})
            print(f"cmd={speed} m/s  fall={fell_once.float().mean().item():.1%}")
            for name in WAIST:
                r = rows[name]
                print(
                    f"  {name:18s} mean|tau|={r['mean_abs_torque_Nm']:6.2f}  max|tau|={r['max_abs_torque_Nm']:6.2f}  "
                    f"sat_frac={r['sat_frac_above_66.5Nm']:6.1%}  mean|pos|={r['mean_abs_pos_rad']:.3f} rad"
                )

        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"[OK] saved waist torque probe to {out_path}")


if __name__ == "__main__":
    main()
