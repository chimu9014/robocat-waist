"""Record the righting trajectory (body euler + waist joints + up_z) for analysis.

This exposes the *strategy* the policy uses: which spine axes it bends, how fast the
body reorients, and how that differs across initial tilts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Record an air-righting trajectory.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-AirRighting-S3")
parser.add_argument("--tilt", type=float, default=180.0, help="Initial roll tilt in degrees.")
parser.add_argument("--num_steps", type=int, default=75)
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\air_righting_traj.json")
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

WAIST = ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint")


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, overrides=["physics=isaacsim_physx"])
    env_cfg.scene.num_envs = 1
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
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        robot = env.unwrapped.scene["robot"]
        device = env.unwrapped.device
        names = robot.data.joint_names
        waist_idx = [names.index(n) for n in WAIST]

        env.reset()
        roll0 = math.radians(args_cli.tilt)
        quat = quat_from_euler_xyz(
            torch.tensor(roll0, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        )
        pos = env.unwrapped.scene.env_origins + torch.tensor([0.0, 0.0, 1.5], device=device)
        robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat.repeat(1, 1)], dim=-1))
        robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device))
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(1, robot.num_joints, device=device))

        obs = env.get_observations()
        traj = {k: [] for k in ("t", "roll", "pitch", "yaw", "up_z", "root_z", *WAIST)}
        for step in range(args_cli.num_steps):
            quat_w = robot.data.root_quat_w.torch[0].unsqueeze(0)
            r, p, y = euler_xyz_from_quat(quat_w)
            up = -robot.data.projected_gravity_b.torch[0, 2].item()
            traj["t"].append(step * 0.02)
            traj["roll"].append(round(math.degrees(r[0].item()), 2))
            traj["pitch"].append(round(math.degrees(p[0].item()), 2))
            traj["yaw"].append(round(math.degrees(y[0].item()), 2))
            traj["up_z"].append(round(up, 3))
            traj["root_z"].append(round(robot.data.root_pos_w.torch[0, 2].item(), 3))
            jp = robot.data.joint_pos.torch[0, waist_idx]
            for k, name in enumerate(WAIST):
                traj[name].append(round(math.degrees(jp[k].item()), 2))

            with torch.inference_mode():
                action = policy(obs)
            obs, _, _, _ = env.step(action)

        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(traj, indent=2))

        # Summary stats.
        def peak(key: str) -> float:
            return max(abs(v) for v in traj[key])

        upright_time = next((t for t, u in zip(traj["t"], traj["up_z"]) if u > 0.7), None)
        print(f"[tilt {args_cli.tilt} deg] upright@{upright_time if upright_time is not None else 'never'}s")
        for name in WAIST:
            print(f"  {name:16s} peak {peak(name):+.1f} deg")
        print(f"  body roll peak {peak('roll'):+.1f}  pitch peak {peak('pitch'):+.1f}  yaw peak {peak('yaw'):+.1f}")
        print(f"[OK] saved {out_path}")


if __name__ == "__main__":
    main()
