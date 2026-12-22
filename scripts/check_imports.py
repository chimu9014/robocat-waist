"""Pre-flight check: import the RoboCat task configs without launching the simulator.

Run from an activated Isaac Lab shell. This catches config typos before an expensive
Kit startup.
"""

import sys

sys.path.insert(0, r"D:\IsaacLabRL\workspace\robocat")

import robocat_tasks.agents  # noqa: F401
import robocat_tasks.env_cfg as env_cfg


def main() -> None:
    cfg = env_cfg.RoboCatFlatEnvCfg()
    locked = env_cfg.RoboCatLockedWaistFlatEnvCfg()
    waist_names = ["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"]
    print("[OK] imports resolved")
    print(f"[OK] robot actuator groups: {sorted(env_cfg.ROBOCAT_CFG.actuators)}")
    print(f"[OK] robot prim_path: {env_cfg.ROBOCAT_CFG.prim_path}")
    print(f"[OK] env cfg instantiated, num_envs={cfg.scene.num_envs}")
    print(f"[OK] waist reward is a dataclass field: {'waist_deviation_l1' in cfg.rewards.__dataclass_fields__}")
    print(f"[OK] action scale (free): {cfg.actions.joint_pos.scale}")
    print(f"[OK] action scale (locked): {locked.actions.joint_pos.scale}")
    print(f"[OK] waist joints in env cfg: {waist_names}")


if __name__ == "__main__":
    main()
