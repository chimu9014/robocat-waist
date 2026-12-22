"""Quick diagnostic: foot world-z and the mocap flight reward components."""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--checkpoint", default="")
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import gymnasium as gym  # noqa: PLC0415

        import robocat_tasks  # noqa: PLC0415
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg  # noqa: PLC0415
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415
        from robocat_tasks.env_cfg import RoboCatMocapGallopEnvCfg  # noqa: PLC0415
        from robocat_tasks.mocap_env import _sample_flight, mocap_flight_track  # noqa: PLC0415

        robocat_tasks.register_tasks()
        cfg = RoboCatMocapGallopEnvCfg()
        cfg.sim.physics = physics_cfg
        cfg.scene.num_envs = args_cli.num_envs
        env = gym.make("Isaac-Velocity-Flat-RoboCat-MocapGallop", cfg=cfg)
        uenv = env.unwrapped
        robot = uenv.scene["robot"]
        fi = [robot.data.body_names.index(n) for n in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]

        policy = None
        if args_cli.checkpoint:
            agent_cfg = resolve_task_config("Isaac-Velocity-Flat-RoboCat-MocapGallop", "rsl_rl_cfg_entry_point", overrides=[])[1]
            agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
            wrapped = RslRlVecEnvWrapper(env)
            runner = create_rsl_rl_runner(wrapped, agent_cfg, log_dir=None)
            runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
            policy = runner.get_inference_policy(device=uenv.device)

        env.reset()
        zs = []
        flight_rew = []
        flight_mask = []
        obs = env.reset()[0]
        for _ in range(30):
            if policy is not None:
                with torch.no_grad():
                    obs, *_ = env.step(policy(obs))
            else:
                env.step(torch.zeros(args_cli.num_envs, 16, device="cuda:0"))
            zs.append(robot.data.body_pos_w[:, fi, 2].detach().cpu())
            flight_rew.append(mocap_flight_track(uenv).detach().cpu())
            flight_mask.append(_sample_flight(uenv._ref, uenv._ref_time).detach().cpu())

        z = torch.cat(zs)  # (steps, N, 4)
        fr = torch.cat(flight_rew)  # (steps, N)
        fm = torch.cat(flight_mask)  # (steps, N)
        print(f"foot z min/mean/max: {float(z.min()):.4f} / {float(z.mean()):.4f} / {float(z.max()):.4f}")
        print(f"min-over-feet z mean: {float(z.min(dim=-1).values.mean()):.4f}")
        print(f"flight mask mean: {float(fm.mean()):.4f}")
        print(f"mocap_flight_track reward mean: {float(fr.mean()):.5f}  max: {float(fr.max()):.5f}")
        env.close()


if __name__ == "__main__":
    main()
