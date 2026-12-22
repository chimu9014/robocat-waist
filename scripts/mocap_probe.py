"""Evaluate a mocap-imitation policy: waist participation, flight, gait and foot tracking.

Run (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/mocap_probe.py \
        --checkpoint .../model_599.pt \
        --speeds 2.0,2.5,3.0 \
        --num_envs 256 --num_steps 250
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="Isaac-Velocity-Flat-RoboCat-MocapGallop")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=250)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--speeds", type=str, default="2.0,2.5,3.0")
parser.add_argument("--out", type=str, default=r"D:\IsaacLabRL\workspace\robocat\reports\mocap_probe.json")
parser.add_argument(
    "--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp", "ovphysx", "physx"]
)
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import robocat_tasks  # noqa: PLC0415
        from isaaclab.managers import SceneEntityCfg  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import (  # noqa: PLC0415
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415
        from robocat_tasks.gaits import bound_gait_components  # noqa: PLC0415
        from robocat_tasks.mocap_env import _sample_feet, current_feet_root_local  # noqa: PLC0415

        robocat_tasks.register_tasks()
        env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=[])
        env_cfg.sim.physics = physics_cfg
        env_cfg.scene.num_envs = args_cli.num_envs
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device
        env_cfg.seed = agent_cfg.seed

        import gymnasium as gym  # noqa: PLC0415

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(
            args_cli.checkpoint,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        contact = unwrapped.scene.sensors["contact_forces"]
        foot_ids, foot_names = contact.find_sensors(".*_foot", preserve_order=True)
        foot_body_idx = [robot.data.body_names.index(n) for n in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]
        names = robot.data.joint_names
        pitch_idx = names.index("waist_pitch_joint")
        roll_idx = [names.index(n) for n in ("front_roll_joint", "rear_roll_joint")]
        thigh_idx = [names.index(n) for n in ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")]
        calf_idx = [names.index(n) for n in ("FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint")]

        device = unwrapped.device
        results = {}
        for speed in [float(s) for s in args_cli.speeds.split(",") if s.strip()]:
            unwrapped.cfg.commands.base_velocity.ranges.lin_vel_x = (speed, speed)
            unwrapped.cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
            unwrapped.cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
            unwrapped.cfg.commands.base_velocity.heading_command = False

            obs, _ = env.reset()
            vx_sum = 0.0
            flight_sum = 0.0
            flight_pos_sum = 0.0
            pitch_abs_sum = 0.0
            pitch_vel_abs_sum = 0.0
            foot_err_sum = 0.0
            pitch_max = 0.0
            thigh_dev_sum = torch.zeros(args_cli.num_envs, device=device)
            front_sync_sum = 0.0
            rear_sync_sum = 0.0
            anti_sum = 0.0
            diag_sum = 0.0
            count = 0

            for step in range(args_cli.num_steps):
                with torch.no_grad():
                    actions = policy(obs)
                obs, *_ = env.step(actions)
                if step < args_cli.skip:
                    continue
                count += 1
                vx = robot.data.root_lin_vel_b.torch[:, 0]
                vx_sum += float(vx.mean().item())
                net = torch.norm(contact.data.net_forces_w, dim=-1)
                in_contact = net[:, foot_ids] > 1.0
                flight_sum += float((~in_contact).all(dim=-1).float().mean().item())
                foot_z = robot.data.body_pos_w[:, foot_body_idx, 2]
                flight_pos_sum += float((foot_z > 0.06).all(dim=-1).float().mean().item())
                pitch = robot.data.joint_pos.torch[:, pitch_idx]
                pitch_abs_sum += float(pitch.abs().mean().item())
                pitch_vel_abs_sum += float(robot.data.joint_vel.torch[:, pitch_idx].abs().mean().item())
                pitch_max = max(pitch_max, float(pitch.abs().max().item()))

                # foot-track error vs the current reference (de-meaned, trunk-local)
                cur = current_feet_root_local(unwrapped)
                cur = cur - cur.mean(dim=1, keepdim=True)
                ref = _sample_feet(unwrapped._ref, unwrapped._ref_time)
                ref = ref - ref.mean(dim=1, keepdim=True)
                foot_err_sum += float(((cur - ref).pow(2).sum(dim=-1).mean(dim=-1)).mean().item())

                dev = robot.data.joint_pos.torch[:, thigh_idx] - robot.data.default_joint_pos.torch[:, thigh_idx]
                thigh_dev_sum += dev.abs().sum(dim=-1)
                bc = bound_gait_components(unwrapped, SceneEntityCfg("robot"))
                front_sync_sum += float(bc["front_sync"].mean().item())
                rear_sync_sum += float(bc["rear_sync"].mean().item())
                anti_sum += float(bc["anti"].mean().item())
                diag_sum += float(bc["diag_trot"].mean().item())

            n = max(count, 1)
            results[f"{speed:.1f}"] = {
                "vx": round(vx_sum / n, 3),
                "flight_fraction": round(flight_sum / n, 4),
                "flight_pos_fraction": round(flight_pos_sum / n, 4),
                "waist_pitch_abs_deg": round(float(torch.tensor(pitch_abs_sum / n)) * 57.2958, 2),
                "waist_pitch_vel_abs_deg_s": round(float(torch.tensor(pitch_vel_abs_sum / n)) * 57.2958, 2),
                "waist_pitch_max_deg": round(pitch_max * 57.2958, 2),
                "foot_err_m": round(foot_err_sum / n, 4),
                "thigh_dev_sum_rad": round(float((thigh_dev_sum / n).mean().item()), 3),
                "front_sync": round(front_sync_sum / n, 3),
                "rear_sync": round(rear_sync_sum / n, 3),
                "anti": round(anti_sum / n, 3),
                "diag_trot": round(diag_sum / n, 3),
            }
            print(f"[speed {speed}] {results[f'{speed:.1f}']}")

        env.close()
        Path(args_cli.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args_cli.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[RESULT] wrote {args_cli.out}")


if __name__ == "__main__":
    main()
