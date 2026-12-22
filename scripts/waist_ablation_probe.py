"""Compare the flexible vs soft-locked running ablation.

For a fixed forward-velocity command, reports the achieved forward speed, the root height
and the RMS swing amplitude of the four waist joints. The soft-locked arm should show near-zero
waist amplitude while the flexible arm shows how much the spine participates in the gallop.
"""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=6.5)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--num_steps", type=int, default=300)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()

WAIST = ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint")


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
        from isaaclab.utils.seed import configure_seed  # noqa: PLC0415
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
        if args_cli.seed is not None:
            cfg.seed = args_cli.seed
        configure_seed(cfg.seed)

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        names = list(robot.data.joint_names)
        waist_idx = [names.index(n) for n in WAIST if n in names]

        obs, _ = env.reset()
        vx_sum = torch.zeros((), device=ue.device)
        z_sum = torch.zeros((), device=ue.device)
        waist_sq = torch.zeros((), device=ue.device)
        n = 0
        for step in range(args_cli.num_steps):
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            vx_sum += robot.data.root_lin_vel_b.torch[:, 0].sum()
            z_sum += robot.data.root_pos_w.torch[:, 2].sum()
            if waist_idx:
                q = robot.data.joint_pos.torch[:, waist_idx]
                waist_sq += (q * q).sum()
            n += ue.num_envs

        achieved = (vx_sum / n).item()
        mean_z = (z_sum / n).item()
        waist_rms = (waist_sq / (n * max(len(waist_idx), 1))).sqrt().item() if waist_idx else 0.0
        print(
            f"[RESULT] task={args_cli.task} speed_cmd={args_cli.speed} "
            f"achieved_vx={achieved:.3f} mean_root_z={mean_z:.3f} waist_rms_rad={waist_rms:.4f} "
            f"waist_rms_deg={waist_rms * 57.2958:.2f}"
        )
        env.close()


if __name__ == "__main__":
    main()
