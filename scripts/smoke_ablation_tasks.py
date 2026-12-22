"""Smoke test for the straight-line running ablation task pair.

Loads the flexible and rigid 2x-body fully-extendable gallop tasks and prints the
joint list and action dimension so we can confirm the waist is free in the flexible
arm and absent in the rigid arm before launching the long trainings.
"""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument(
    "--physics",
    default="isaacsim_physx",
    choices=["isaacsim_physx", "newton_mjwarp"],
)
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import gymnasium as gym  # noqa: PLC0415

        import robocat_tasks  # noqa: PLC0415
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

        robocat_tasks.register_tasks()
        env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=[])
        env_cfg.sim.physics = physics_cfg
        env_cfg.scene.num_envs = 1

        env = gym.make(args_cli.task, cfg=env_cfg)
        robot = env.unwrapped.scene["robot"]
        print(f"[SMOKE] task={args_cli.task}")
        print(f"[SMOKE] num_joints={robot.num_joints}")
        print(f"[SMOKE] joint_names={list(robot.data.joint_names)}")
        print(f"[SMOKE] action_space={env.action_space}")
        env.close()


if __name__ == "__main__":
    main()
