"""RoboCat task registration for the Isaac Lab CLI.

The training script passes ``--external_callback robocat_tasks.register_tasks`` so the
``Isaac-Velocity-Flat-RoboCat`` gym task is registered before the CLI resolves task configs.
"""

import gymnasium as gym


def register_tasks() -> None:
    """Register the RoboCat velocity-tracking task(s) with gymnasium."""
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-LongJump",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatLongJumpEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Rigid",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Locked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatLockedWaistFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-ImplicitLocked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatImplicitLockedFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Implicit",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatImplicitWaistFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-ImplicitFast",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatImplicitWaistFastEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-ImplicitSprint",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatImplicitWaistSprintEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-ImplicitMaxSpeed",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatImplicitWaistMaxSpeedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Gallop",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Gallop35",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallop35EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapGallop",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapGallopEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapSpine",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapSpineEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahSpine",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahSpineEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahSpineLegs4xLoose",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahSpineLegs4xLooseEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahSpineLegs4x",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahSpineLegs4xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2x",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xStage1",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xStage1EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextend",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLocked",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockedK2000",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockedK2000EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockPitch",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockPitchEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRoll",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockYaw",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockYawEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitch",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyPitchEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRoll",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYaw",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyYawEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRollNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyRollNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyYawNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyYawNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyPitchNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyPitchNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockPitchNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockPitchNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRollNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockRollNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockYawNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockYawNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockedNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockedNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLowBand",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLowBandEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockFrontRoll",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockFrontRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendLockRearRoll",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendLockRearRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyFrontRoll",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyFrontRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendOnlyRearRoll",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendOnlyRearRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextend",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapFootBody2xFullextendEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextendStage0",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapFootBody2xFullextendStage0EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextendHigh",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapFootBody2xFullextendHighEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapFootBody2xFullextendLocked",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapFootBody2xFullextendLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapFootBody2xFullextend",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapFootBody2xFullextendEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapFootBody2xFullextendStage0",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapFootBody2xFullextendStage0EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextend",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapBasePitchBody2xFullextendEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextendStage0",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapBasePitchBody2xFullextendStage0EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextendStage1",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapBasePitchBody2xFullextendStage1EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchBody2xFullextendStage69",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapBasePitchBody2xFullextendStage69EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapBasePitchOriginal",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapBasePitchOriginalEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMocapFootBody2xFullextendHigh",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMocapFootBody2xFullextendHighEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendCalfFast",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendCalfFastEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendK100",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendK100EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendK400",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendK400EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendNoPitchRew",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendNoPitchRewEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-MocapCheetahBody2xFullextendH040",
        entry_point=f"{__name__}.mocap_env:RoboCatMocapEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatMocapCheetahBody2xFullextendH040EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-TurnFlex",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatTurnFlexEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-TurnRigid",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatTurnRigidEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-TurnSoftLocked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatTurnSoftLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Gallop4555",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallop4555EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Gallop57",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallop57EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs2x",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs2xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs3x",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs3xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4x",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLocked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs2xLocked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs2xLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs3xLocked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs3xLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLocked",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLockedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLockedRigidReward",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLockedRigidRewardEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs2xLockedRigidReward",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs2xLockedRigidRewardEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs3xLockedRigidReward",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs3xLockedRigidRewardEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLockedRigidReward",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLockedRigidRewardEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose69",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose69EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose46",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose46EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose68",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose68EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose68CalfRegear",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose68CalfRegearEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLongbody68",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLongbody68EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLongbody68CalfRegear",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLongbody68CalfRegearEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLongbodyLongcalf68",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLongbodyLongcalf68EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLongbodyLongcalf2_810",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLongbodyLongcalf2_810EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose79",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose79EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose710",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose710EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopLegs4xLoose69Rebalance",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopLegs4xLoose69RebalanceEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopFlex",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopFlexEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopBody2xFullextend",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopBody2xFullextendEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopBody2xFullextendStage1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopBody2xFullextendStage1EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-GallopBody2xFullextendStage0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatGallopBody2xFullextendStage0EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidFast",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidFastEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidSprint",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidSprintEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidMaxSpeed",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidMaxSpeedEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallop46",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallop46EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs2x",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallop46Legs2xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs3x",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallop46Legs3xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallop46Legs4x",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallop46Legs4xEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallop46Loose",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallop46LooseEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallopBody2xFullextend",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallopBody2xFullextendEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallopBody2xFullextendStage1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallopBody2xFullextendStage1EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidGallopBody2xFullextendStage0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidGallopBody2xFullextendStage0EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Bound",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatBoundEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Bound34",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatBound34EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Bound45",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatBound45EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-Bound56",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatBound56EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-AirRighting-S1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatAirRightingS1EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-AirRighting-S2",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatAirRightingS2EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-AirRighting-S3",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatAirRightingS3EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-AirRighting-SO3",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatAirRightingSO3EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-AirRighting-NoRoll",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:RoboCatAirRightingNoRollEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidBound",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidBoundEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidBound34",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidBound34EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidBound45",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidBound45EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidBound56",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidBound56EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidAirRighting-S1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidAirRightingS1EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidAirRighting-S2",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidAirRightingS2EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidAirRighting-S3",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidAirRightingS3EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id="Isaac-Velocity-Flat-RoboCat-RigidAirRighting-SO3",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rigid_env_cfg:RoboCatRigidAirRightingSO3EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:RoboCatFlatPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
