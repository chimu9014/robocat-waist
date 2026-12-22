"""Smoke test for the RoboCat mocap-imitation environment.

Builds the env with a handful of environments, steps it with a standing target, and
reports body names, observation shape, reward value and numerical health. This catches
body-name typos and observation/reward wiring errors before a full training run.

Run (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/mocap_smoke.py --device cuda:0 --num_envs 64
"""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_steps", type=int, default=100)
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        # Import USD/IsaacLab-touching modules only after Kit has started.
        import torch  # noqa: PLC0415

        from robocat_tasks.env_cfg import RoboCatMocapGallopEnvCfg  # noqa: PLC0415
        from robocat_tasks.mocap_env import RoboCatMocapEnv  # noqa: PLC0415

        cfg = RoboCatMocapGallopEnvCfg()
        # The task config carries a physics preset; bind the concrete backend resolved by the launcher.
        cfg.sim.physics = physics_cfg
        cfg.scene.num_envs = args_cli.num_envs
        env = RoboCatMocapEnv(cfg)

        robot = env.scene["robot"]
        print(f"[INFO] joint names: {robot.data.joint_names}")
        print(f"[INFO] body names: {robot.data.body_names}")
        print(f"[INFO] ref_duration={env._ref_duration:.3f}s")

        obs, extras = env.reset()
        policy_obs = obs["policy"]
        print(f"[INFO] policy obs shape: {tuple(policy_obs.shape)}")
        print(f"[INFO] action shape: {tuple(env.action_manager.action.shape)}")

        target = robot.data.default_joint_pos.torch.clone()
        for step in range(args_cli.num_steps):
            obs, reward, terminated, truncated, extras = env.step(target)
            if step % 20 == 0 or step == args_cli.num_steps - 1:
                r = reward.mean().item()
                finite = bool(torch.isfinite(reward).all() and torch.isfinite(obs["policy"]).all())
                print(
                    f"[step {step:3d}] reward={r:.4f} finite={finite} "
                    f"ref_time_mean={env._ref_time.mean().item():.3f}"
                )
            if not torch.isfinite(reward).all() or not torch.isfinite(obs["policy"]).all():
                print("[FAIL] non-finite reward/obs")
                raise SystemExit(1)

        print("[RESULT] OK: mocap env steps cleanly.")
        env.close()


if __name__ == "__main__":
    main()
