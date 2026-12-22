"""Render a short clip of the RoboCat flexible-waist policy running, saving frames and a GIF.

The camera follows the robot while a fixed forward velocity command is applied.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Capture a RoboCat run as frames + GIF.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-ImplicitFast")
parser.add_argument("--num_steps", type=int, default=300, help="Env steps (300 * 0.02 = 6.0 s).")
parser.add_argument("--speed", type=float, default=2.0, help="Forward velocity command [m/s].")
parser.add_argument("--out_dir", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\frames")
parser.add_argument("--every", type=int, default=15, help="Save a frame every N env steps.")
parser.add_argument("--slow", type=float, default=1.0, help="Playback slow-motion factor (0.2 = 5x slower).")
parser.add_argument("--width", type=int, default=960, help="Camera image width.")
parser.add_argument("--height", type=int, default=540, help="Camera image height.")
parser.add_argument("--dist", type=float, default=4.0, help="Camera side distance from the robot [m].")
parser.add_argument("--cam_z", type=float, default=0.55, help="Camera height offset [m].")
parser.add_argument("--target_z", type=float, default=0.3, help="Camera look-at height [m].")
add_launcher_args(parser)
args_cli = parser.parse_args()

# Resolve configs before launching Kit (config-level imports only).
import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def main() -> None:
    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.sensors import CameraCfg  # noqa: PLC0415

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, overrides=["physics=isaacsim_physx"])
    env_cfg.scene.num_envs = 1
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.speed, args_cli.speed)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.scene.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        update_period=0.02,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
    )
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    with launch_simulation(cfg=env_cfg, launcher_args=args_cli):
        import torch  # noqa: PLC0415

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
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        out_dir = Path(args_cli.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        camera = env.unwrapped.scene["camera"]
        robot = env.unwrapped.scene["robot"]
        cmd = env.unwrapped.command_manager.get_command("base_velocity")

        obs, _ = env.reset()
        frames = []
        for step in range(args_cli.num_steps):
            cmd[:] = torch.tensor([args_cli.speed, 0.0, 0.0], device=env.unwrapped.device)
            with torch.inference_mode():
                action = policy(obs)
            obs, _, _, _ = env.step(action)

            if step % args_cli.every == 0:
                root = robot.data.root_pos_w.torch[0]
                root_quat = robot.data.root_quat_w.torch[0]
                from isaaclab.utils.math import quat_apply  # noqa: PLC0415

                # Camera stays on the robot's left side, perpendicular to its heading.
                side = quat_apply(root_quat, torch.tensor([0.0, 1.0, 0.0], device=root.device))
                eye = root + side * args_cli.dist + torch.tensor([0.0, 0.0, args_cli.cam_z], device=root.device)
                target = root + torch.tensor([0.0, 0.0, args_cli.target_z], device=root.device)
                camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
                rgb = camera.data.output["rgb"][0, ..., :3].cpu().numpy().astype("uint8")
                frames.append(Image.fromarray(rgb))
                frames[-1].save(out_dir / f"frame_{step:04d}.png")

        if frames:
            gif_path = out_dir / "robocat_run.gif"
            duration = int(round(args_cli.every * 0.02 / args_cli.slow * 1000))
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=max(duration, 20),
                loop=0,
            )
            print(f"[OK] saved {len(frames)} frames and GIF to {gif_path}")


if __name__ == "__main__":
    main()
