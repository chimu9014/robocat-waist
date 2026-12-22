"""Aggregate spine usage over many random-orientation righting episodes.

For each episode we record the peak |joint| of the four waist axes and the final
up_z. This reveals whether the policy rights itself by rolling (front/rear roll)
or by the cat-like bend+twist (pitch + yaw).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

parser = argparse.ArgumentParser(description="Aggregate air-righting spine usage.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-AirRighting-SO3")
parser.add_argument("--num_episodes", type=int, default=200)
parser.add_argument("--num_steps", type=int, default=75)
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\air_righting_strategy.json")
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
        names = robot.data.joint_names
        waist_idx = [names.index(n) for n in WAIST]

        acc = {n: [] for n in WAIST}
        up0s, up1s = [], []
        for _ep in range(args_cli.num_episodes):
            obs, _ = env.reset()
            up0 = -robot.data.projected_gravity_b.torch[0, 2].item()
            peaks = {n: 0.0 for n in WAIST}
            max_up = up0
            for _step in range(args_cli.num_steps):
                # Measure the orientation before stepping so we never read the
                # post-timeout-reset state.
                last_up = -robot.data.projected_gravity_b.torch[0, 2].item()
                max_up = max(max_up, last_up)
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, _, _ = env.step(action)
                jp = robot.data.joint_pos.torch[0, waist_idx].abs()
                for k, name in enumerate(WAIST):
                    peaks[name] = max(peaks[name], jp[k].item())
            for name in WAIST:
                acc[name].append(peaks[name])
            up0s.append(up0)
            up1s.append(max_up)

        # Focus on episodes that actually started upside-down.
        down = [i for i, u in enumerate(up0s) if u < 0.0]
        report = {"num_episodes": args_cli.num_episodes, "num_started_down": len(down), "mean_initial_up_z": sum(up0s) / len(up0s), "mean_max_up_z": sum(up1s) / len(up1s)}
        print(f"[{args_cli.task}] episodes={args_cli.num_episodes} started_down={len(down)}")
        print(f"  mean up_z {report['mean_initial_up_z']:+.3f} -> max {report['mean_max_up_z']:+.3f}")
        for name in WAIST:
            all_deg = [math.degrees(a) for a in acc[name]]
            down_deg = [math.degrees(acc[name][i]) for i in down]
            mean_all = sum(all_deg) / len(all_deg)
            mean_down = (sum(down_deg) / len(down_deg)) if down_deg else 0.0
            report[name + "_mean_all_deg"] = round(mean_all, 1)
            report[name + "_mean_down_deg"] = round(mean_down, 1)
            print(f"  {name:18s} peak |q| mean {mean_all:5.1f} deg  (started-down {mean_down:5.1f} deg)")

        out_path = Path(args_cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"[OK] saved {out_path}")

if __name__ == "__main__":
    main()
