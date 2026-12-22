"""Measure joint positions / velocities / torques vs limits for a running policy."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=8.4)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\joint_saturation.json")
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import gymnasium as gym  # noqa: PLC0415

        import robocat_tasks  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import (  # noqa: PLC0415
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

        robocat_tasks.register_tasks()
        cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=[])
        cfg.sim.physics = physics_cfg
        cfg.scene.num_envs = args_cli.num_envs
        cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.speed, args_cli.speed)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands.base_velocity.heading_command = False
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        names = robot.data.joint_names
        leg_idx = [i for i, n in enumerate(names) if any(k in n for k in ("thigh", "calf", "hip"))]

        obs, _ = env.reset()
        q_list = []
        dq_list = []
        tau_list = []
        for step in range(args_cli.num_steps):
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            q_list.append(robot.data.joint_pos.torch[:, leg_idx].detach().cpu())
            dq_list.append(robot.data.joint_vel.torch[:, leg_idx].detach().cpu())
            tau_list.append(robot.data.applied_torque[:, leg_idx].detach().cpu())

        q = torch.cat(q_list, dim=0)  # (steps*N, nleg)
        dq = torch.cat(dq_list, dim=0)
        tau = torch.cat(tau_list, dim=0)
        lim = robot.data.joint_pos_limits.torch[0, leg_idx].detach().cpu()  # (nleg, 2)

        # effort limits from the leg actuator config
        effort_lim = {
            "hip": 94.8,
            "thigh": 94.8,
            "calf": 181.72,
        }

        # actuator velocity limits (from the 4x leg actuator config)
        vel_lim = {
            "hip": 120.4,
            "thigh": 120.4,
            "calf": 62.8,
        }

        out = {}
        for j, i in enumerate(leg_idx):
            n = names[i]
            qj = q[:, j]
            dqj = dq[:, j]
            tauj = tau[:, j]
            # fraction of time within 3 deg of a position limit
            near = ((qj - lim[j, 0]).abs() < 0.05) | ((qj - lim[j, 1]).abs() < 0.05)
            key = next((k for k in ("hip", "thigh", "calf") if k in n), "?")
            out[n] = {
                "pos_range_deg": [round(float(qj.min()) * 57.3, 1), round(float(qj.max()) * 57.3, 1)],
                "limit_deg": [round(float(lim[j, 0]) * 57.3, 1), round(float(lim[j, 1]) * 57.3, 1)],
                "near_limit_frac": round(float(near.float().mean()), 3),
                "max_vel_rad_s": round(float(dqj.abs().max()), 1),
                "vel_limit_rad_s": vel_lim.get(key, 0),
                "max_torque_Nm": round(float(tauj.abs().max()), 1),
                "effort_limit_Nm": effort_lim.get(key, 0),
            }

        print(json.dumps(out, indent=2))
        with open(args_cli.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[RESULT] wrote {args_cli.out}")
        env.close()


if __name__ == "__main__":
    main()
