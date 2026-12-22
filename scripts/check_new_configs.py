# -*- coding: utf-8 -*-
"""Pre-flight check for the supplementary-experiment task configs (no simulator)."""

import sys

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

import gymnasium as gym  # noqa: F401

import robocat_tasks  # noqa: F401
import robocat_tasks.env_cfg as env_cfg
import robocat_tasks.rigid_env_cfg as rigid_cfg


def main() -> None:
    robocat_tasks.register_tasks()

    k100 = env_cfg.RoboCatMocapCheetahBody2xFullextendK100EnvCfg()
    k400 = env_cfg.RoboCatMocapCheetahBody2xFullextendK400EnvCfg()
    no_pitch_s1 = env_cfg.RoboCatMocapCheetahBody2xNoPitchRewEnvCfg()
    no_pitch_s2 = env_cfg.RoboCatMocapCheetahBody2xFullextendNoPitchRewEnvCfg()
    rigid69 = rigid_cfg.RoboCatRigidMocapBasePitchBody2xFullextendStage69EnvCfg()

    assert k100.scene.robot.actuators["waist"].stiffness == 100.0
    assert k400.scene.robot.actuators["waist"].stiffness == 400.0
    assert no_pitch_s1.rewards.mocap_waist_pitch_track is None
    assert no_pitch_s2.rewards.mocap_waist_pitch_track is None
    assert rigid69.commands.base_velocity.ranges.lin_vel_x == (6.0, 9.0)
    assert rigid69.rewards.mocap_base_pitch_track is not None

    ids = [
        "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendK100",
        "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendK400",
        "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xNoPitchRew",
        "Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendNoPitchRew",
        "Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextendStage69",
    ]
    for tid in ids:
        spec = gym.spec(tid)
        print(f"[OK] {tid} -> {spec.entry_point}")
    print("[OK] all new configs resolve")


if __name__ == "__main__":
    main()
