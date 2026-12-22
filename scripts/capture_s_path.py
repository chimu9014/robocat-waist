"""Render an S-path maneuver clip from a high follow camera (shows the slalom path)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-TurnFlex")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=4.0)
parser.add_argument("--yaw_amp", type=float, default=2.5)
parser.add_argument("--yaw_freq", type=float, default=0.5)
parser.add_argument("--num_steps", type=int, default=400)
parser.add_argument("--every", type=int, default=2)
parser.add_argument("--slow", type=float, default=0.2)
parser.add_argument("--out_dir", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\frames_s_path")
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--cam_z", type=float, default=5.0)
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import gymnasium as gym  # noqa: PLC0415
        import isaaclab.sim as sim_utils  # noqa: PLC0415
        import robocat_tasks  # noqa: PLC0415
        from isaaclab.sensors import CameraCfg  # noqa: PLC0415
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
        cfg.scene.num_envs = 1
        cfg.scene.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            update_period=0.02,
            height=args_cli.height,
            width=args_cli.width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
        )
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        camera = ue.scene["camera"]
        cmd = ue.command_manager.get_command("base_velocity")
        dt = ue.step_dt

        out_dir = Path(args_cli.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        obs, _ = env.reset()
        # Keep the camera fixed in the lateral (y) direction so the slalom path is visible.
        fixed_y = float(robot.data.root_pos_w.torch[0, 1].item())
        frames = []
        for step in range(args_cli.num_steps):
            t = step * dt
            yaw_cmd = args_cli.yaw_amp * math.sin(2 * math.pi * args_cli.yaw_freq * t)
            cmd[:] = torch.tensor([args_cli.speed, 0.0, yaw_cmd], device=ue.device)
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step % args_cli.every == 0:
                root = robot.data.root_pos_w.torch[0]
                # follow only the forward (x) motion, keep y fixed so the S shape shows up
                eye = torch.tensor([root[0], fixed_y, args_cli.cam_z], device=root.device)
                target = torch.tensor([root[0], fixed_y, 0.0], device=root.device)
                camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
                rgb = camera.data.output["rgb"][0, ..., :3].cpu().numpy().astype("uint8")
                frames.append(Image.fromarray(rgb))
                frames[-1].save(out_dir / f"frame_{step:04d}.png")

        if frames:
            gif_path = out_dir / "robocat_s_path.gif"
            duration = int(round(args_cli.every * 0.02 / args_cli.slow * 1000))
            frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=max(duration, 20), loop=0)
            print(f"[OK] saved {len(frames)} frames and GIF to {gif_path}")
        env.close()


if __name__ == "__main__":
    main()
