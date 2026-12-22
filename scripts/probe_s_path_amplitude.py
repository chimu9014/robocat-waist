"""Record the actual S-path trajectory and compute lateral / heading amplitude."""

from __future__ import annotations

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-TurnFlex")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=4.0)
parser.add_argument("--yaw_amp", type=float, default=2.5)
parser.add_argument("--yaw_freq", type=float, default=0.5)
parser.add_argument("--num_steps", type=int, default=400)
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
        cfg.scene.num_envs = 1
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        cmd = ue.command_manager.get_command("base_velocity")
        dt = ue.step_dt

        obs, _ = env.reset()
        xs, ys, yaws = [], [], []
        for step in range(args_cli.num_steps):
            t = step * dt
            yaw_cmd = args_cli.yaw_amp * math.sin(2 * math.pi * args_cli.yaw_freq * t)
            cmd[:] = torch.tensor([args_cli.speed, 0.0, yaw_cmd], device=ue.device)
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            p = robot.data.root_pos_w.torch[0]
            q = robot.data.root_quat_w.torch[0]
            xs.append(float(p[0]))
            ys.append(float(p[1]))
            # Isaac Lab quaternion is (x, y, z, w) scalar-last
            x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            yaws.append(yaw)

        # align the world-frame trajectory to the mean heading (so forward = +x, lateral = y)
        n = len(yaws)
        mean_yaw = math.atan2(sum(math.sin(v) for v in yaws), sum(math.cos(v) for v in yaws))
        fwd = []
        lat = []
        for i in range(n):
            dx = xs[i] - xs[0]
            dy = ys[i] - ys[0]
            # rotate by -mean_yaw
            c, s = math.cos(mean_yaw), math.sin(mean_yaw)
            fwd.append(c * dx + s * dy)
            lat.append(-s * dx + c * dy)
        lat_amp = max(abs(v) for v in lat)

        # unwrap heading relative to its mean
        unwrapped = []
        prev = 0.0
        for v in yaws:
            d = v - mean_yaw
            while d - prev > math.pi:
                d -= 2 * math.pi
            while d - prev < -math.pi:
                d += 2 * math.pi
            unwrapped.append(d)
            prev = d
        yaw_amp = max(abs(v) for v in unwrapped)
        # theoretical values
        th_yaw_amp = args_cli.yaw_amp / (2 * math.pi * args_cli.yaw_freq)  # rad
        th_lat_amp = args_cli.speed * th_yaw_amp / (2 * math.pi * args_cli.yaw_freq)  # m
        print(f"lateral_amplitude={lat_amp:.3f} m (theoretical {th_lat_amp:.3f} m)")
        print(f"heading_amplitude={math.degrees(yaw_amp):.1f} deg (theoretical {math.degrees(th_yaw_amp):.1f} deg)")
        print(f"forward_distance={fwd[-1]:.2f} m over {n * dt:.1f} s")
        env.close()


if __name__ == "__main__":
    main()
