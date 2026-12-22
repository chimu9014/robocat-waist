"""Compare joint order / default pose between the standard and loose-limit robots."""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

parser = argparse.ArgumentParser()
parser.add_argument("--physics", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()


def main() -> None:
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        import torch  # noqa: PLC0415

        import isaaclab.sim as sim_utils  # noqa: PLC0415
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: PLC0415
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: PLC0415
        from isaaclab.utils import configclass  # noqa: PLC0415

        import robocat_tasks.env_cfg as E  # noqa: PLC0415

        @configclass
        class SC(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
            r1 = ArticulationCfg(
                prim_path="/World/r1",
                spawn=sim_utils.UsdFileCfg(usd_path=E.USD_PATH, activate_contact_sensors=False),
                actuators={"a": E._LEGS_ACTUATOR},
            )
            r2 = ArticulationCfg(
                prim_path="/World/r2",
                spawn=sim_utils.UsdFileCfg(usd_path=E.USD_PATH_LOOSE, activate_contact_sensors=False),
                actuators={"a": E._LEGS_ACTUATOR},
            )

        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device, physics=physics_cfg))
        sc = InteractiveScene(SC(num_envs=1, env_spacing=5.0, replicate_physics=True))
        sim.reset()
        for k in ("r1", "r2"):
            r = sc[k]
            print(f"{k} joints:", list(r.data.joint_names))
            print(f"{k} default:", [round(float(x), 3) for x in r.data.default_joint_pos[0]])


if __name__ == "__main__":
    main()
