"""Capture the air-righting maneuver from an exact initial roll tilt.

Uses a fixed front-view camera (looking down the body x-axis) so a roll flip shows
as rotation in the image plane. The root pose is overwritten to the requested tilt.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from PIL import Image

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import quat_from_euler_xyz

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Capture air-righting from an exact tilt.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-AirRighting-S3")
parser.add_argument("--tilt", type=float, default=90.0, help="Initial roll tilt in degrees.")
parser.add_argument("--num_steps", type=int, default=75)
parser.add_argument("--every", type=int, default=1)
parser.add_argument("--slow", type=float, default=0.25, help="Playback slow-motion factor.")
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=360)
parser.add_argument("--cam_dist", type=float, default=5.0, help="Camera distance from the drop axis.")
parser.add_argument("--cam_height", type=float, default=1.3, help="Camera eye height.")
parser.add_argument("--cam_target_z", type=float, default=0.9, help="Camera look-at height.")
parser.add_argument("--focal", type=float, default=18.0, help="Camera focal length (smaller = wider FOV).")
parser.add_argument("--side", action="store_true", help="Side view (perpendicular to the body x-axis) instead of front view.")
parser.add_argument("--out_dir", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\frames_airrighting")
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def main() -> None:
    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.sensors import CameraCfg  # noqa: PLC0415

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, overrides=["physics=isaacsim_physx"])
    env_cfg.scene.num_envs = 1
    env_cfg.scene.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        update_period=0.02,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=args_cli.focal,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
    )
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
        env.reset()

        roll = math.radians(args_cli.tilt)
        quat = quat_from_euler_xyz(
            torch.tensor(roll, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        )
        pos = env.unwrapped.scene.env_origins + torch.tensor([0.0, 0.0, 1.5], device=device)
        robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat.repeat(1, 1)], dim=-1))
        robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=device))
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(1, robot.num_joints, device=device))

        camera = env.unwrapped.scene["camera"]
        if args_cli.side:
            eye = torch.tensor([0.0, args_cli.cam_dist, args_cli.cam_height], device=device)
        else:
            eye = torch.tensor([args_cli.cam_dist, 0.0, args_cli.cam_height], device=device)
        target = torch.tensor([0.0, 0.0, args_cli.cam_target_z], device=device)
        camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))

        out_dir = Path(args_cli.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        obs = env.get_observations()
        frames = []
        for step in range(args_cli.num_steps):
            with torch.inference_mode():
                action = policy(obs)
            obs, _, _, _ = env.step(action)
            if step % args_cli.every == 0:
                rgb = camera.data.output["rgb"][0, ..., :3].cpu().numpy().astype("uint8")
                frames.append(Image.fromarray(rgb))
                frames[-1].save(out_dir / f"frame_{step:04d}.png")

        if frames:
            gif_path = out_dir / "robocat_run.gif"
            duration = int(round(args_cli.every * 0.02 / args_cli.slow * 1000))
            frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=max(duration, 20), loop=0)
            print(f"[OK] saved {len(frames)} frames and GIF to {gif_path}")


if __name__ == "__main__":
    main()
