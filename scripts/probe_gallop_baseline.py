"""Minimal probe: velocity + flight + contact for any velocity-tracking checkpoint."""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-Gallop")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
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
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device
        cfg.seed = agent_cfg.seed

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        cs = ue.scene.sensors["contact_forces"]
        foot_ids, _ = cs.find_sensors(".*_foot", preserve_order=True)
        body_names = robot.data.body_names
        foot_body_idx = [body_names.index(n) for n in ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]]

        obs, _ = env.reset()
        vx_sum = 0.0
        flight_sum = 0.0
        flight_pos_sum = 0.0
        cmd_sum = 0.0
        cnt = 0
        for step in range(args_cli.num_steps):
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            cnt += 1
            vx_sum += float(robot.data.root_lin_vel_b.torch[:, 0].mean().item())
            cmd_sum += float(ue.command_manager.get_command("base_velocity")[:, 0].mean().item())
            net = torch.norm(cs.data.net_forces_w, dim=-1)
            in_contact = net[:, foot_ids] > 1.0
            flight_sum += float((~in_contact).all(dim=-1).float().mean().item())
            foot_z = robot.data.body_pos_w[:, foot_body_idx, 2]
            flight_pos_sum += float((foot_z > 0.06).all(dim=-1).float().mean().item())

        print(
            f"[RESULT] vx={vx_sum / cnt:.3f} cmd={cmd_sum / cnt:.3f} "
            f"flight_contact={flight_sum / cnt:.4f} flight_pos={flight_pos_sum / cnt:.4f}"
        )
        env.close()


if __name__ == "__main__":
    main()
