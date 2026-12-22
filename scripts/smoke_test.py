"""Smoke test: import the RoboCat USD, lock the 4-DOF waist at neutral and the
legs at a standing pose with PD actuators, then step physics and report whether
the robot stays upright without numerical blow-up.

Run (from an activated Isaac Lab shell):
    python workspace/robocat/scripts/smoke_test.py --device cuda:0
"""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser(description="RoboCat articulation smoke test.")
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--num_steps", type=int, default=400, help="Physics steps at dt=0.005 (400 = 2.0 s).")
parser.add_argument("--dt", type=float, default=0.005, help="Physics time step [s].")
add_launcher_args(parser)
args_cli = parser.parse_args()

USD_PATH = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat\robocat.usda"


def main() -> None:
    """Launch the simulation and step the robot in a locked standing pose."""
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        # Import USD-touching modules only after Kit has started (required for PhysX runs).
        import torch  # noqa: PLC0415

        import isaaclab.sim as sim_utils  # noqa: PLC0415
        from isaaclab.actuators import DCMotorCfg  # noqa: PLC0415
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: PLC0415
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: PLC0415
        from isaaclab.utils import configclass  # noqa: PLC0415

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            """Single-env scene: ground + light + the RoboCat articulation."""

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
                            ".*_hip_joint": 23.7,
                            ".*_thigh_joint": 23.7,
                            ".*_calf_joint": 45.43,
                        },
                        actuator_velocity_limit={
                            ".*_hip_joint": 30.1,
                            ".*_thigh_joint": 30.1,
                            ".*_calf_joint": 15.7,
                        },
                        saturation_effort={
                            ".*_hip_joint": 23.7,
                            ".*_thigh_joint": 23.7,
                            ".*_calf_joint": 45.43,
                        },
                    ),
                    "waist": DCMotorCfg(
                        joint_names_expr=[
                            "front_roll_joint",
                            "waist_pitch_joint",
                            "waist_yaw_joint",
                            "rear_roll_joint",
                        ],
                        stiffness=200.0,
                        damping=20.0,
                        actuator_effort_limit=30.0,
                        actuator_velocity_limit=10.0,
                        saturation_effort=30.0,
                    ),
                },
            )

        torch.manual_seed(0)
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=physics_cfg)
        )
        scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0, replicate_physics=True))
        sim.reset()

        robot = scene["robot"]
        print(f"[INFO] joints: {robot.num_joints}")
        print(f"[INFO] bodies: {robot.num_bodies}")
        print(f"[INFO] joint names: {robot.data.joint_names}")

        waist_names = ["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"]
        waist_ids = [robot.data.joint_names.index(n) for n in waist_names]

        # Write the default (standing) state into the simulator.
        robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch.clone())
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()

        target = robot.data.default_joint_pos.torch.clone()
        sim_dt = sim.get_physics_dt()

        root_zs = []
        failed = False
        for step in range(args_cli.num_steps):
            robot.actuators.target_command.set_position_index(value=target)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim_dt)

            root_pos = robot.data.root_pos_w.torch[0]
            root_zs.append(float(root_pos[2]))
            if not torch.isfinite(root_pos).all() or not torch.isfinite(robot.data.joint_pos.torch).all():
                print(f"[FAIL] non-finite state at step {step}")
                failed = True
                break
            if step % 50 == 0 or step == args_cli.num_steps - 1:
                waist = robot.data.joint_pos.torch[0, waist_ids]
                print(
                    f"[step {step:4d}] root_z={root_pos[2]:.4f} "
                    f"roll_front={waist[0]:+.4f} pitch={waist[1]:+.4f} "
                    f"yaw={waist[2]:+.4f} roll_rear={waist[3]:+.4f}"
                )

        root_z0, root_z1 = root_zs[0], root_zs[-1]
        drop = root_z0 - root_z1
        print("-" * 60)
        if failed:
            print("[RESULT] FAIL: numerical blow-up detected.")
            raise SystemExit(1)
        if not (0.05 < root_z1 < 0.75):
            print(f"[RESULT] FAIL: final root height {root_z1:.3f} m out of expected range.")
            raise SystemExit(1)
        print(f"[RESULT] OK: robot stands. root_z {root_z0:.3f} -> {root_z1:.3f} m (drop {drop:.3f} m).")


if __name__ == "__main__":
    main()
