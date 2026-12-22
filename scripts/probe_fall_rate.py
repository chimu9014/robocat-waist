"""Measure fall rate and success rate of a running policy at a fixed speed."""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=8.4)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--num_steps", type=int, default=500)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--fall_height", type=float, default=0.25)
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
        num_envs = ue.num_envs
        fell = torch.zeros(num_envs, dtype=torch.bool, device=ue.device)
        terminated = torch.zeros(num_envs, dtype=torch.bool, device=ue.device)

        obs, _ = env.reset()
        for step in range(args_cli.num_steps):
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            root_z = robot.data.root_pos_w.torch[:, 2]
            fell |= root_z < args_cli.fall_height
            # episodes that got reset early: episode_length_buf small right after reset
            if hasattr(ue, "episode_length_buf"):
                terminated |= ue.episode_length_buf <= 1

        fall_rate = fell.float().mean().item()
        # success = never fell and never terminated early
        success = (~fell & ~terminated).float().mean().item()
        print(f"[RESULT] speed={args_cli.speed} num_envs={num_envs} fall_rate={fall_rate:.4f} early_term_rate={terminated.float().mean().item():.4f} success_rate={success:.4f}")
        env.close()


if __name__ == "__main__":
    main()
