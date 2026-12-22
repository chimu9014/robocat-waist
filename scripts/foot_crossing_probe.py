"""Measure whether same-side front/rear feet actually overlap in 3D.

Records the four feet's world positions and computes, for each same-side pair
(FL-RL and FR-RR), the minimum 3D distance and the minimum fore-aft (x) gap. A negative
fore-aft gap means the front foot passed behind the rear foot; a 3D distance below the
foot radius means a real geometric overlap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Probe front/rear foot spatial overlap.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose69")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--speeds", type=str, default="7.0,8.0,9.0")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\foot_crossing_probe.json")
add_launcher_args(parser)
args_cli = parser.parse_args()

import robocat_tasks  # noqa: E402

robocat_tasks.register_tasks()
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def main() -> None:
    speeds = [float(s) for s in args_cli.speeds.split(",") if s.strip()]
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, overrides=["physics=isaacsim_physx"]
    )
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False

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
        contact = env.unwrapped.scene.sensors["contact_forces"]
        _, foot_names = contact.find_sensors(".*_foot", preserve_order=True)
        body_names = robot.data.body_names
        foot_body_idx = [body_names.index(n) for n in foot_names]
        fl = foot_names.index("FL_foot")
        fr = foot_names.index("FR_foot")
        rl = foot_names.index("RL_foot")
        rr = foot_names.index("RR_foot")

        num_envs = env.unwrapped.num_envs
        device = env.unwrapped.device
        cmd = env.unwrapped.command_manager.get_command("base_velocity")

        results = []
        for speed in speeds:
            obs, _ = env.reset()
            fell_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
            foot_pos = torch.zeros(args_cli.num_steps, num_envs, len(foot_names), 3, device=device)

            for step in range(args_cli.num_steps):
                cmd[:] = torch.tensor([speed, 0.0, 0.0], device=device)
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, _, _ = env.step(action)
                fell_once |= robot.data.root_pos_w.torch[:, 2] < 0.25
                foot_pos[step] = robot.data.body_link_pose_w.torch[:, foot_body_idx, 0:3]

            never_fell = (~fell_once).nonzero(as_tuple=False).flatten().tolist()
            min3d_L, min3d_R, mingap_L, mingap_R = [], [], [], []
            cross_L = cross_R = 0
            for e in never_fell:
                p = foot_pos[args_cli.skip :, e].cpu().numpy()  # (T,4,3)
                dL = np.linalg.norm(p[:, fl] - p[:, rl], axis=1)
                dR = np.linalg.norm(p[:, fr] - p[:, rr], axis=1)
                min3d_L.append(float(dL.min()))
                min3d_R.append(float(dR.min()))
                gapL = (p[:, fl, 0] - p[:, rl, 0]).min()
                gapR = (p[:, fr, 0] - p[:, rr, 0]).min()
                mingap_L.append(float(gapL))
                mingap_R.append(float(gapR))
                if gapL < 0:
                    cross_L += 1
                if gapR < 0:
                    cross_R += 1

            row = {
                "command_speed": speed,
                "min_3d_dist_m": {
                    "L": round(float(np.min(min3d_L)), 3),
                    "R": round(float(np.min(min3d_R)), 3),
                },
                "min_foreaft_gap_m": {
                    "L": round(float(np.min(mingap_L)), 3),
                    "R": round(float(np.min(mingap_R)), 3),
                },
                "foreaft_crossing_frac": {
                    "L": round(cross_L / max(len(never_fell), 1), 4),
                    "R": round(cross_R / max(len(never_fell), 1), 4),
                },
            }
            results.append(row)
            print(
                f"cmd={speed} min3d=({row['min_3d_dist_m']['L']},{row['min_3d_dist_m']['R']}) "
                f"gap=({row['min_foreaft_gap_m']['L']},{row['min_foreaft_gap_m']['R']}) "
                f"cross=({row['foreaft_crossing_frac']['L']},{row['foreaft_crossing_frac']['R']})"
            )

        out = Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"task": args_cli.task, "checkpoint": args_cli.checkpoint, "results": results}, indent=2, ensure_ascii=False))
        print(f"[OK] saved foot crossing probe to {out}")


if __name__ == "__main__":
    main()
