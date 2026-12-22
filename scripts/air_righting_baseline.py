"""Measure the zero-action (passive) reorientation baseline of the air-righting task.

For a set of initial roll tilts, drop the robot with zero actions and record the
orientation (up_z = -projected_gravity[2]) at the end of the free-fall window.
This passive drift is what a trained policy must beat; the flexible/rigid comparison
should be read as "net righting" relative to these baselines.
"""

from __future__ import annotations

import argparse
import math
import sys

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import quat_from_euler_xyz

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Air-righting passive baseline sweep.")
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-AirRighting-S3")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_steps", type=int, default=20)
parser.add_argument("--tilts", type=str, default="30,60,90,120,150,180")
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=["physics=isaacsim_physx"])
    env_cfg.scene.num_envs = args_cli.num_envs

    with launch_simulation(cfg=env_cfg, launcher_args=args_cli):
        from isaaclab.envs import ManagerBasedRLEnv  # noqa: PLC0415

        env = ManagerBasedRLEnv(cfg=env_cfg)
        robot = env.scene["robot"]
        device = env.device
        tilts = [float(x) for x in args_cli.tilts.split(",") if x.strip()]
        action = torch.zeros(env.num_envs, robot.num_joints, device=device)

        for deg in tilts:
            roll = math.radians(deg)
            env.reset()

            # Override the root pose to the exact tilt, at rest, in mid-air.
            quat = quat_from_euler_xyz(
                torch.tensor(roll, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
            )
            pos = env.scene.env_origins + torch.tensor([0.0, 0.0, 1.5], device=device)
            root_pose = torch.cat([pos, quat.repeat(env.num_envs, 1)], dim=-1)
            robot.write_root_pose_to_sim_index(root_pose=root_pose)
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(env.num_envs, 6, device=device))
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(env.num_envs, robot.num_joints, device=device))

            up0 = -robot.data.projected_gravity_b.torch[:, 2].mean().item()
            for _step in range(args_cli.num_steps):
                env.step(action)
            up1 = -robot.data.projected_gravity_b.torch[:, 2].mean().item()
            print(f"tilt={deg:>3.0f} deg  up_z {up0:+.3f} -> {up1:+.3f}  (passive drift {up1 - up0:+.3f})")


if __name__ == "__main__":
    main()
