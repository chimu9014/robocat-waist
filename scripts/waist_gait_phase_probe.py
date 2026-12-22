"""Phase/frequency analysis of waist-vs-leg coordination in the running ablation.

For a fixed forward-velocity command, records the waist joint trajectories and the four
thigh joints, then reports the dominant gait frequency and the phase offset between each
waist DOF and the hind/fore leg swing. This turns the 'compliance conservation' observed
in the 2^3 ablation into a mechanism: which DOF couples to the legs, and at what phase.
"""

from __future__ import annotations

import argparse

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--speed", type=float, default=8.4)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_steps", type=int, default=400)
parser.add_argument("--skip", type=int, default=50)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()

WAIST = ("front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint")
THIGHS = ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")


def _dominant(signal: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Return (frequency, phase, amplitude) of the dominant non-DC spectral component."""
    x = signal - signal.mean()
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=dt)
    band = (freqs > 0.5) & (freqs < 20.0)
    i = int(np.argmax(np.abs(X) * band))
    # convert the FFT bin magnitude to the time-domain sinusoid amplitude (A = 2|X|/N)
    amp = 2.0 * float(np.abs(X[i])) / len(x)
    return float(freqs[i]), float(np.angle(X[i])), amp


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
        from isaaclab.utils.seed import configure_seed  # noqa: PLC0415
        from isaaclab_tasks.utils import resolve_task_config  # noqa: PLC0415

        robocat_tasks.register_tasks()
        cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=[])
        cfg.sim.physics = physics_cfg
        cfg.scene.num_envs = args_cli.num_envs
        cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.speed, args_cli.speed)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands.base_velocity.heading_command = False
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.device = args_cli.device
        if args_cli.seed is not None:
            cfg.seed = args_cli.seed
        configure_seed(cfg.seed)

        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg))
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        ue = env.unwrapped
        robot = ue.scene["robot"]
        names = list(robot.data.joint_names)
        waist_idx = [names.index(n) for n in WAIST if n in names]
        thigh_idx = [names.index(n) for n in THIGHS]

        obs, _ = env.reset()
        # ensemble-average over envs: use the mean joint trajectory
        series: dict[str, list[float]] = {}
        for step in range(args_cli.num_steps):
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if step < args_cli.skip:
                continue
            for j, name in enumerate(WAIST):
                if name in names:
                    series.setdefault(name, []).append(robot.data.joint_pos.torch[0, waist_idx[j]].item())
            for j, name in enumerate(THIGHS):
                series.setdefault(name, []).append(robot.data.joint_pos.torch[0, thigh_idx[j]].item())

        dt = ue.step_dt
        arr = {k: np.asarray(v) for k, v in series.items()}
        rl = arr["RL_thigh_joint"]
        fl = arr["FL_thigh_joint"]
        g_freq, _, _ = _dominant(rl, dt)
        print(f"[RESULT] task={args_cli.task} speed={args_cli.speed}")
        print(f"[GAIT] dominant_freq={g_freq:.2f} Hz")
        for name in WAIST:
            if name not in arr:
                continue
            f, ph, amp = _dominant(arr[name], dt)
            # phase difference to hind and fore leg swing at the gait frequency
            def _phase_at(sig: np.ndarray, freq: float) -> float:
                x = sig - sig.mean()
                X = np.fft.rfft(x)
                freqs = np.fft.rfftfreq(len(x), d=dt)
                i = int(np.argmin(np.abs(freqs - freq)))
                return float(np.angle(X[i]))

            p_waist = _phase_at(arr[name], g_freq)
            p_rl = _phase_at(rl, g_freq)
            p_fl = _phase_at(fl, g_freq)
            d_rl = np.degrees((p_waist - p_rl + np.pi) % (2 * np.pi) - np.pi)
            d_fl = np.degrees((p_waist - p_fl + np.pi) % (2 * np.pi) - np.pi)
            print(
                f"[PHASE] {name}: amp={amp:.3f} rad ({np.degrees(amp):.1f} deg) "
                f"phase_vs_RL={d_rl:+.1f} deg phase_vs_FL={d_fl:+.1f} deg"
            )
        env.close()


if __name__ == "__main__":
    main()
