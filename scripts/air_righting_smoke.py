"""Physics sanity check for the air-righting task.

Builds the fully-supine (180 deg) variant and steps it with zero actions. A
correctly configured task must keep the body inverted during free fall (no
external torque), and the waist joint limits must reflect the widened range.
"""

from __future__ import annotations

import argparse
import sys

import torch

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Air-righting physics smoke test.")
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-AirRighting-S3")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_steps", type=int, default=25)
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
        names = robot.data.joint_names

        # Report waist joint position limits.
        for n in ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"):
            if n in names:
                idx = names.index(n)
                lo = robot.data.joint_pos_limits.torch[0, idx, 0].item()
                hi = robot.data.joint_pos_limits.torch[0, idx, 1].item()
                print(f"[LIMIT] {n}: [{lo:.3f}, {hi:.3f}]")

        obs, _ = env.reset()
        p0 = robot.data.projected_gravity_b.torch[0].clone()
        print(f"[INIT] projected_gravity = {p0.tolist()} (upside-down expected ~[0,0,1])")
        print(f"[INIT] root_ang_vel_b = {robot.data.root_ang_vel_b.torch[0].tolist()}")
        print(f"[INIT] root_lin_vel_b = {robot.data.root_lin_vel_b.torch[0].tolist()}")

        action = torch.zeros(env.num_envs, robot.num_joints, device=env.device)
        for _step in range(args_cli.num_steps):
            env.step(action)
            if _step % 5 == 0:
                print(
                    f"[step {_step:2d}] ang_vel={robot.data.root_ang_vel_b.torch[0].tolist()} "
                    f"z={robot.data.root_pos_w.torch[0, 2].item():.3f}"
                )

        p1 = robot.data.projected_gravity_b.torch[0].clone()
        root_z = robot.data.root_pos_w.torch[0, 2].item()
        print(f"[AFTER {args_cli.num_steps} steps] projected_gravity = {p1.tolist()}  root_z = {root_z:.3f}")
        drift = float(torch.norm(p1 - p0).item())
        print(f"[INFO] orientation drift = {drift:.3f}")
        if drift > 0.25:
            print("[WARN] large drift: the body reoriented without any action (external torque?)")
        else:
            print("[OK] body stayed inverted with zero actions (angular momentum conserved).")


if __name__ == "__main__":
    main()
