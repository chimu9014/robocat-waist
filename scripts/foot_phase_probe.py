"""Probe the four feet's contact phase at high speed (numpy, minimal).

For each foot this measures the phase of its touchdown relative to the FL foot's stride
clock (0-1, one full stride). Same-side front/rear feet landing near phase 0 is the
signature of the front foot back-swing and rear foot forward-swing colliding.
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

parser = argparse.ArgumentParser(description="Probe footfall phase.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose69")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--speeds", type=str, default="8.0,9.0,9.5")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\foot_phase_probe.json")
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

        contact = env.unwrapped.scene.sensors["contact_forces"]
        foot_ids, foot_names = contact.find_sensors(".*_foot", preserve_order=True)
        fl = foot_names.index("FL_foot")

        robot = env.unwrapped.scene["robot"]
        body_names = robot.data.body_names
        foot_body_idx = [body_names.index(n) for n in foot_names]

        num_envs = env.unwrapped.num_envs
        device = env.unwrapped.device
        cmd = env.unwrapped.command_manager.get_command("base_velocity")

        results = []
        for speed in speeds:
            obs, _ = env.reset()
            fell_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
            contact_hist = torch.zeros(args_cli.num_steps, num_envs, len(foot_ids), device=device)

            for step in range(args_cli.num_steps):
                cmd[:] = torch.tensor([speed, 0.0, 0.0], device=device)
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, _, _ = env.step(action)
                fell_once |= robot.data.root_pos_w.torch[:, 2] < 0.25
                # Ground contact from foot height (immune to self-collision pollution):
                # the foot collision sphere (r=0.022 m) rests with its center ~0.02 m up.
                foot_z = robot.data.body_link_pose_w.torch[:, foot_body_idx, 2]
                contact_hist[step] = (foot_z < 0.035).float()

            never_fell = (~fell_once).nonzero(as_tuple=False).flatten().tolist()
            phase_acc = {n: [] for n in foot_names}
            stride_freq_acc = []
            for e in never_fell:
                c = contact_hist[args_cli.skip :, e].cpu().numpy()  # (T,4)
                edges = [(c[1:, k] > c[:-1, k]).nonzero()[0] for k in range(4)]
                fl_edges = edges[fl]
                if len(fl_edges) < 2:
                    continue
                stride = fl_edges[-1] - fl_edges[0]
                if stride < 2:
                    continue
                n_strides = len(fl_edges) - 1
                stride_freq_acc.append(n_strides / (int(stride) * 0.02))
                for k, name in enumerate(foot_names):
                    ph = []
                    for r in edges[k]:
                        prev = fl_edges[fl_edges <= r]
                        if len(prev) == 0:
                            continue
                        ph.append(float(((int(r) - int(prev[-1])) % int(stride)) / int(stride)))
                    if ph:
                        phase_acc[name].append(float(np.mean(ph)))

            row = {"command_speed": speed}
            row["stride_freq_hz"] = round(float(np.mean(stride_freq_acc)), 3) if stride_freq_acc else None
            row["foot_phase"] = {k: round(float(np.mean(v)), 3) if v else None for k, v in phase_acc.items()}
            results.append(row)
            print(f"cmd={speed} stride_f={row['stride_freq_hz']} phase={row['foot_phase']}")

        out = Path(args_cli.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"task": args_cli.task, "checkpoint": args_cli.checkpoint, "results": results}, indent=2, ensure_ascii=False))
        print(f"[OK] saved foot phase probe to {out}")


if __name__ == "__main__":
    main()
