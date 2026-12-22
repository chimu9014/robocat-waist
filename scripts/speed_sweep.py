"""Measure the achievable forward speed of a trained RoboCat policy.

For a list of fixed forward-velocity commands, runs the deterministic (greedy)
policy and reports the steady-state forward speed actually achieved plus the
fall rate. This is the same measurement for the flexible-waist and rigid-trunk
variants, so the two can be compared head-to-head.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Sweep forward-command speeds for a RoboCat policy.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-Bound")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--num_steps", type=int, default=250, help="Env steps per speed (250 * 0.02 = 5.0 s).")
parser.add_argument("--skip", type=int, default=50, help="Transient steps to ignore (50 = 1.0 s).")
parser.add_argument("--fall_height", type=float, default=0.25)
parser.add_argument("--speeds", type=str, default="1.5,2.0,2.5,3.0,3.5,4.0,4.5")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\speed_sweep.json")
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    speeds = [float(s) for s in args_cli.speeds.split(",") if s.strip()]
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import gymnasium as gym  # noqa: PLC0415
        from isaaclab.managers import SceneEntityCfg  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import (  # noqa: PLC0415
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

        import robocat_tasks  # noqa: PLC0415
        from robocat_tasks.gaits import bound_gait_components  # noqa: PLC0415

        robocat_tasks.register_tasks()
        cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=[])
        cfg.sim.physics = physics_cfg
        cfg.scene.num_envs = args_cli.num_envs
        cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands.base_velocity.heading_command = False

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        robot = env.unwrapped.scene["robot"]
        device = env.unwrapped.device
        cmd = env.unwrapped.command_manager.get_command("base_velocity")

        results = []
        for speed in speeds:
            obs, _ = env.reset()
            fell_once = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
            vx_sum = torch.zeros((), dtype=torch.float32, device=device)
            count = torch.zeros((), dtype=torch.float32, device=device)
            front_sum = torch.zeros((), dtype=torch.float32, device=device)
            rear_sum = torch.zeros((), dtype=torch.float32, device=device)
            anti_sum = torch.zeros((), dtype=torch.float32, device=device)
            bound_sum = torch.zeros((), dtype=torch.float32, device=device)

            for step in range(args_cli.num_steps):
                cmd[:] = torch.tensor([speed, 0.0, 0.0], device=device)
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, _, _ = env.step(action)

                root_z = robot.data.root_pos_w.torch[:, 2]
                vx = robot.data.root_lin_vel_b.torch[:, 0]
                fell_once |= root_z < args_cli.fall_height
                if step >= args_cli.skip:
                    alive = (~fell_once).float()
                    vx_sum += (alive * vx).sum()
                    count += alive.sum()
                    c = bound_gait_components(env.unwrapped, SceneEntityCfg("robot"))
                    front_sum += (alive * c["front_sync"]).sum()
                    rear_sum += (alive * c["rear_sync"]).sum()
                    anti_sum += (alive * c["anti"]).sum()
                    bound_sum += (alive * c["bound"]).sum()

            achieved = (vx_sum / count.clamp(min=1.0)).item()
            fall_rate = fell_once.float().mean().item()
            row = {
                "command_speed": speed,
                "achieved_speed": round(achieved, 3),
                "fall_rate": round(fall_rate, 4),
                "success_rate": round(1.0 - fall_rate, 4),
                "bound_score": round((bound_sum / count.clamp(min=1.0)).item(), 3),
                "front_sync": round((front_sum / count.clamp(min=1.0)).item(), 3),
                "rear_sync": round((rear_sum / count.clamp(min=1.0)).item(), 3),
                "anti_phase": round((anti_sum / count.clamp(min=1.0)).item(), 3),
            }
            results.append(row)
            print(
                f"cmd={speed:>4.1f} -> achieved={achieved:>5.2f}  fall={fall_rate:>6.1%}  "
                f"bound={row['bound_score']:.2f}  front={row['front_sync']:.2f}  rear={row['rear_sync']:.2f}"
            )

        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"task": args_cli.task, "checkpoint": args_cli.checkpoint, "results": results}
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"[OK] saved speed sweep to {out_path}")


if __name__ == "__main__":
    main()
