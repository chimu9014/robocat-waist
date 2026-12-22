"""S-path maneuver probe: inject a sinusoidal yaw-rate command and measure agility."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-TurnFlex")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=4.0)
parser.add_argument("--yaw_amp", type=float, default=2.5)
parser.add_argument("--yaw_freq", type=float, default=0.5)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_steps", type=int, default=400)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\s_path.json")
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import math  # noqa: PLC0415

        import torch  # noqa: PLC0415

        import gymnasium as gym  # noqa: PLC0415

        import robocat_tasks  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import (  # noqa: PLC0415
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )
        from isaaclab.utils.seed import configure_seed  # noqa: PLC0415
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

        robocat_tasks.register_tasks()
        cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=[])
        cfg.sim.physics = physics_cfg
        cfg.scene.num_envs = args_cli.num_envs
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device
        if args_cli.seed is not None:
            cfg.seed = args_cli.seed
        configure_seed(cfg.seed)

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        names = robot.data.joint_names
        has_waist = "waist_yaw_joint" in names
        yaw_idx = names.index("waist_yaw_joint") if has_waist else -1
        froll_idx = names.index("front_roll_joint") if has_waist else -1
        rroll_idx = names.index("rear_roll_joint") if has_waist else -1
        leg_idx = [i for i, n in enumerate(names) if any(k in n for k in ("_hip_joint", "_thigh_joint", "_calf_joint"))]
        cmd = ue.command_manager.get_command("base_velocity")
        dt = ue.step_dt

        obs, _ = env.reset()
        vx_sum = 0.0
        yaw_err_sum = 0.0
        yaw_abs_sum = 0.0
        roll_abs_sum = 0.0
        leg_torque_sum = 0.0
        yaw_max = 0.0
        lat_sum = 0.0
        n = 0
        for step in range(args_cli.num_steps):
            t = step * dt
            yaw_cmd = args_cli.yaw_amp * math.sin(2 * math.pi * args_cli.yaw_freq * t)
            cmd[:] = torch.tensor([args_cli.speed, 0.0, yaw_cmd], device=ue.device)
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            n += 1
            vx_sum += float(robot.data.root_lin_vel_b.torch[:, 0].mean().item())
            yaw_err_sum += abs(float(robot.data.root_ang_vel_w.torch[:, 2].mean().item()) - yaw_cmd)
            lat_sum += float(robot.data.root_lin_vel_w.torch[:, 1].mean().item())
            leg_torque_sum += float(robot.data.applied_torque[:, leg_idx].abs().sum(dim=-1).mean().item())
            if has_waist:
                yaw_abs_sum += float(robot.data.joint_pos.torch[:, yaw_idx].abs().mean().item())
                roll_abs_sum += float(
                    robot.data.joint_pos.torch[:, [froll_idx, rroll_idx]].abs().sum(dim=-1).mean().item()
                )
                yaw_max = max(yaw_max, float(robot.data.joint_pos.torch[:, yaw_idx].abs().max().item()))

        out = {
            "speed_mean": round(vx_sum / n, 3),
            "yaw_track_err_mean_rad_s": round(yaw_err_sum / n, 3),
            "lateral_vel_mean": round(lat_sum / n, 3),
            "leg_torque_sum_Nm": round(leg_torque_sum / n, 2),
        }
        if has_waist:
            out.update(
                {
                    "waist_yaw_abs_mean_deg": round(yaw_abs_sum / n * 57.3, 2),
                    "waist_yaw_max_deg": round(yaw_max * 57.3, 2),
                    "waist_roll_abs_mean_deg": round(roll_abs_sum / n * 57.3, 2),
                }
            )
        print(json.dumps(out, indent=2))
        with open(args_cli.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[RESULT] wrote {args_cli.out}")
        env.close()


if __name__ == "__main__":
    main()
