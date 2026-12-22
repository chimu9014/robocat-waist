"""Open-loop cheetah-style bound gallop diagnostic for RoboCat.

Commands a fixed bound gait (front legs in phase, rear legs in phase, front-rear
anti-phase) with an explicit waist-pitch flexion-extension coordinated to the stride.
The goal is to check whether a hand-designed cheetah-like motion is physically
trackable, and whether the spine actually flexes when it is scripted to.
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser(description="RoboCat open-loop cheetah-style bound gallop.")
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--num_steps", type=int, default=1200, help="Physics steps (1200 * 0.005 = 6.0 s).")
parser.add_argument("--freq", type=float, default=2.5, help="Bound frequency [Hz].")
parser.add_argument("--thigh_amp", type=float, default=0.6, help="Thigh swing amplitude [rad].")
parser.add_argument("--calf_amp", type=float, default=0.5, help="Calf swing amplitude [rad].")
parser.add_argument("--pitch_amp", type=float, default=0.4, help="Waist pitch flexion amplitude [rad].")
parser.add_argument("--torque_scale", type=float, default=1.0, help="Leg torque limit multiplier.")
parser.add_argument("--waist_stiffness", type=float, default=200.0, help="Waist PD stiffness [N*m/rad].")
parser.add_argument("--waist_effort", type=float, default=300.0, help="Waist actuator saturation torque [N*m].")
add_launcher_args(parser)
args_cli = parser.parse_args()

USD_PATH = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat\robocat.usda"


def main() -> None:
    """Launch the simulation and run the fixed bound gallop."""
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import isaaclab.sim as sim_utils  # noqa: PLC0415
        from isaaclab.actuators import DCMotorCfg  # noqa: PLC0415
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: PLC0415
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: PLC0415
        from isaaclab.utils import configclass  # noqa: PLC0415

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
            light = AssetBaseCfg(
                prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            )
            robot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                spawn=sim_utils.UsdFileCfg(usd_path=USD_PATH),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 0.42),
                    joint_pos={
                        ".*L_hip_joint": 0.1,
                        ".*R_hip_joint": -0.1,
                        "F[L,R]_thigh_joint": 0.8,
                        "R[L,R]_thigh_joint": 1.0,
                        ".*_calf_joint": -1.5,
                        ".*_roll_joint": 0.0,
                        ".*_pitch_joint": 0.0,
                        ".*_yaw_joint": 0.0,
                    },
                    joint_vel={".*": 0.0},
                ),
                actuators={
                    "legs": DCMotorCfg(
                        joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                        stiffness=25.0,
                        damping=0.5,
                        actuator_effort_limit={
                            ".*_hip_joint": 23.7 * args_cli.torque_scale,
                            ".*_thigh_joint": 23.7 * args_cli.torque_scale,
                            ".*_calf_joint": 45.43 * args_cli.torque_scale,
                        },
                        saturation_effort={
                            ".*_hip_joint": 23.7 * args_cli.torque_scale,
                            ".*_thigh_joint": 23.7 * args_cli.torque_scale,
                            ".*_calf_joint": 45.43 * args_cli.torque_scale,
                        },
                        actuator_velocity_limit={
                            ".*_hip_joint": 30.1,
                            ".*_thigh_joint": 30.1,
                            ".*_calf_joint": 15.70,
                        },
                        joint_effort_limit={
                            ".*_hip_joint": 23.7 * args_cli.torque_scale,
                            ".*_thigh_joint": 23.7 * args_cli.torque_scale,
                            ".*_calf_joint": 45.43 * args_cli.torque_scale,
                        },
                    ),
                    "waist": DCMotorCfg(
                        joint_names_expr=[
                            "front_roll_joint",
                            "waist_pitch_joint",
                            "waist_yaw_joint",
                            "rear_roll_joint",
                        ],
                        stiffness=args_cli.waist_stiffness,
                        damping=4.0,
                        actuator_effort_limit=args_cli.waist_effort,
                        saturation_effort=args_cli.waist_effort,
                        actuator_velocity_limit=30.0,
                    ),
                },
            )

        torch.manual_seed(0)
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=0.005, device=args_cli.device, physics=physics_cfg)
        )
        scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0, replicate_physics=True))
        sim.reset()
        robot = scene["robot"]
        robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()

        names = robot.data.joint_names
        default_pos = robot.data.default_joint_pos.torch.clone()
        dt = sim.get_physics_dt()
        omega = 2.0 * math.pi * args_cli.freq

        # Bound: front pair together, rear pair together, front-rear anti-phase.
        phase = {"FL": 0.0, "FR": 0.0, "RL": math.pi, "RR": math.pi}
        a_hip = 0.05

        waist_ids = [names.index(n) for n in ["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"]]
        pitch_id = names.index("waist_pitch_joint")

        start = robot.data.root_pos_w.torch[0].clone()
        min_z = float(start[2])
        max_abs_pitch = 0.0
        for step in range(args_cli.num_steps):
            t = step * dt
            target = default_pos.clone()
            for leg in ("FL", "FR", "RL", "RR"):
                ph = phase[leg]
                target[0, names.index(f"{leg}_hip_joint")] += a_hip * math.sin(omega * t + ph)
                target[0, names.index(f"{leg}_thigh_joint")] += args_cli.thigh_amp * math.sin(omega * t + ph)
                target[0, names.index(f"{leg}_calf_joint")] += args_cli.calf_amp * math.sin(omega * t + ph + 0.5 * math.pi)
            # Spine flexion-extension at the stride frequency, coordinated with the bound.
            target[0, pitch_id] += args_cli.pitch_amp * math.sin(omega * t)

            robot.actuators.target_command.set_position_index(value=target)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)

            root = robot.data.root_pos_w.torch[0]
            min_z = min(min_z, float(root[2]))
            pitch = float(robot.data.joint_pos.torch[0, pitch_id])
            max_abs_pitch = max(max_abs_pitch, abs(pitch))
            if step % 200 == 0 or step == args_cli.num_steps - 1:
                waist = robot.data.joint_pos.torch[0, waist_ids]
                print(
                    f"[t={t:4.2f}s] x={root[0]:+.3f} y={root[1]:+.3f} z={root[2]:.3f} | "
                    f"waist[rollF,pitch,yaw,rollR]=[{waist[0]:+.3f},{waist[1]:+.3f},{waist[2]:+.3f},{waist[3]:+.3f}]"
                )

        end = robot.data.root_pos_w.torch[0]
        print("-" * 60)
        print(f"[RESULT] forward displacement: {float(end[0] - start[0]):+.3f} m")
        print(f"[RESULT] lateral displacement: {float(end[1] - start[1]):+.3f} m")
        print(f"[RESULT] height: {float(start[2]):.3f} -> {float(end[2]):.3f} m (min {min_z:.3f} m)")
        print(f"[RESULT] max |waist_pitch|: {max_abs_pitch:.3f} rad ({math.degrees(max_abs_pitch):.1f} deg)")
        ok = min_z > 0.12 and abs(float(end[1] - start[1])) < 0.5
        print(f"[RESULT] {'OK: stayed upright and moved' if ok else 'FAIL: fell over or did not stay up'}")


if __name__ == "__main__":
    main()
