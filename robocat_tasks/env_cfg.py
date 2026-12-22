"""RoboCat velocity-tracking environment configuration on flat terrain.

Reuses the Unitree Go2 flat task and swaps in the RoboCat articulation (Go2 legs +
4-DOF active waist), then fixes every ``base`` body-name reference to the split trunks.
"""

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import clone, configclass
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2Rewards

from .gaits import bound_gait_reward, rotary_gallop_reward
from .mocap_env import (
    flight_pos_reward,
    mocap_base_pitch_track,
    mocap_flight_track,
    mocap_foot_track,
    mocap_waist_pitch_track,
    rear_extension_reward,
)


def upright_reward(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward the body being upright: +1 belly-down, -1 belly-up."""
    asset = env.scene[asset_cfg.name]
    proj_g = asset.data.projected_gravity_b.torch
    return -proj_g[:, 2]


def landing_bonus(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Strong signal near the ground: reward being upright just before touchdown."""
    asset = env.scene[asset_cfg.name]
    up_z = -asset.data.projected_gravity_b.torch[:, 2]
    root_z = asset.data.root_pos_w.torch[:, 2]
    return (root_z < 0.5).float() * up_z


def all_feet_air(env, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """Reward the gallop flight phase, gated by forward speed.

    All four feet airborne simultaneously, scaled by the actual forward speed so that
    stationary hopping scores zero. A diagonal trot never scores (always a foot down),
    while a fast gallop flight phase (bound, rotary or transverse) does. The speed gate
    doubles as a curriculum: until the policy runs fast it earns no flight reward, so it
    first learns speed and then shapes the gait toward a true gallop.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net = torch.norm(contact_sensor.data.net_forces_w, dim=-1)  # (N, num_bodies)
    in_contact = net[:, sensor_cfg.body_ids] > threshold  # (N, 4)
    all_air = (~in_contact).all(dim=-1).float()  # (N,)
    fwd_speed = torch.clamp(env.scene["robot"].data.root_lin_vel_b.torch[:, 0], min=0.0)
    return all_air * fwd_speed


def jump_forward(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward forward body velocity, gated on staying upright.

    A falling-forward tumble also has forward velocity; gating on the belly-down projection
    ensures only an upright leap earns this reward.
    """
    asset = env.scene[asset_cfg.name]
    up = torch.clamp(-asset.data.projected_gravity_b.torch[:, 2], min=0.0)
    fwd = torch.clamp(asset.data.root_lin_vel_b.torch[:, 0], min=0.0)
    return up * fwd


def flight_duration_target(
    env, sensor_cfg: SceneEntityCfg, threshold: float = 1.0, target: float = 0.08, sigma: float = 0.05
) -> torch.Tensor:
    """Reward a bounded flight phase: all four feet airborne for about ``target`` seconds.

    Uses the contact sensor's per-foot air time: while all four feet are airborne, the
    minimum of their air times is the duration of the current flight phase. A Gaussian
    window around ``target`` rewards short, cadenced flight phases (a real gallop) and
    suppresses the long ballistic hang-time that the plain ``all_feet_air`` reward caused.
    Speed-gated so a stationary hop scores nothing.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net = torch.norm(contact_sensor.data.net_forces_w, dim=-1)  # (N, num_bodies)
    in_contact = net[:, sensor_cfg.body_ids] > threshold  # (N, 4)
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]  # (N, 4)
    all_air = (air_time > 0.0).all(dim=-1) & (~in_contact).all(dim=-1)  # (N,)
    duration = air_time.min(dim=-1).values  # duration of the current flight phase
    window = torch.exp(-(((duration - target) / sigma) ** 2))
    fwd_speed = torch.clamp(env.scene["robot"].data.root_lin_vel_b.torch[:, 0], min=0.0, max=1.0)
    return all_air.float() * window * fwd_speed


def spine_flexion(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward spinal flexion-extension AMPLITUDE at the stride (resonance) frequency.

    Rewards |pitch position| (excursion from neutral) only while the spine is actually
    moving, so a static bent pose scores nothing and high-frequency ringing scores little
    (small excursion). This targets "larger amplitude at the natural gait frequency", not
    "higher frequency".
    """
    asset = env.scene[asset_cfg.name]
    pitch_idx = asset.data.joint_names.index("waist_pitch_joint")
    pitch_pos = asset.data.joint_pos.torch[:, pitch_idx]
    pitch_vel = asset.data.joint_vel.torch[:, pitch_idx]
    moving = (pitch_vel.abs() > 0.1).float()
    fwd_speed = torch.clamp(asset.data.root_lin_vel_b.torch[:, 0], min=0.0, max=1.0)
    return pitch_pos.abs() * moving * fwd_speed


def trunk_roll(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward trunk roll excursion (front_roll + rear_roll), speed- and movement-gated.

    During a gallop the trunk tends to roll under the asymmetric leg forces; the hips
    (23.7 N m) resist that roll and saturate at top speed. The two waist roll joints
    (300 N m each) can carry that moment instead, so rewarding their excursion lets the
    policy offload the hips and relieve their torque limit.
    """
    asset = env.scene[asset_cfg.name]
    names = asset.data.joint_names
    fi = names.index("front_roll_joint")
    ri = names.index("rear_roll_joint")
    roll_pos = asset.data.joint_pos.torch[:, [fi, ri]]
    roll_vel = asset.data.joint_vel.torch[:, [fi, ri]]
    moving = (roll_vel.abs() > 0.1).any(dim=-1).float()
    fwd_speed = torch.clamp(asset.data.root_lin_vel_b.torch[:, 0], min=0.0, max=1.0)
    return roll_pos.abs().sum(dim=-1) * moving * fwd_speed


def calf_velocity_l1(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Mean absolute calf-joint velocity, used as a penalty.

    At top speed the calves sit at their velocity limit while the thighs and the trunk
    pitch retain headroom. Penalizing calf velocity nudges the policy to produce foot
    speed through the thigh and the trunk pitch instead of the saturated calf.
    """
    asset = env.scene[asset_cfg.name]
    names = asset.data.joint_names
    idx = [names.index(n) for n in ("FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint")]
    return asset.data.joint_vel.torch[:, idx].abs().mean(dim=-1)


def thigh_swing(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Mean thigh swing amplitude (deviation from default), speed-gated.

    The thigh retains ~2.5x velocity headroom while the calf saturates. Rewarding thigh
    swing pulls the policy toward producing foot speed through the thigh and trunk pitch
    instead of cranking the saturated calf.
    """
    asset = env.scene[asset_cfg.name]
    names = asset.data.joint_names
    idx = [names.index(n) for n in ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")]
    dev = asset.data.joint_pos.torch[:, idx] - asset.data.default_joint_pos.torch[:, idx]
    fwd_speed = torch.clamp(asset.data.root_lin_vel_b.torch[:, 0], min=0.0, max=1.0)
    return dev.abs().mean(dim=-1) * fwd_speed


USD_PATH = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat\robocat.usda"
USD_PATH_LOOSE = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_looselimits\robocat_looselimits.usda"
USD_PATH_LONGBODY = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_longbody\robocat_longbody.usda"
USD_PATH_LONGBODY_LONGCALF = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_longbody_longcalf\robocat_longbody_longcalf.usda"
USD_PATH_LONGBODY_LONGCALF2 = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_longbody_longcalf2\robocat_longbody_longcalf2.usda"
USD_PATH_BODY2X = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_body2x_looselimits\robocat_body2x_looselimits.usda"
USD_PATH_BODY2X_FULLEXTEND = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_body2x_fullextend\robocat_body2x_fullextend.usda"

_LEGS_ACTUATOR = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    actuator_effort_limit={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
    saturation_effort={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
    actuator_velocity_limit={".*_hip_joint": 30.1, ".*_thigh_joint": 30.1, ".*_calf_joint": 15.70},
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

_LEGS_ACTUATOR_2X = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    actuator_effort_limit={".*_hip_joint": 47.4, ".*_thigh_joint": 47.4, ".*_calf_joint": 90.86},
    saturation_effort={".*_hip_joint": 47.4, ".*_thigh_joint": 47.4, ".*_calf_joint": 90.86},
    actuator_velocity_limit={".*_hip_joint": 60.2, ".*_thigh_joint": 60.2, ".*_calf_joint": 31.4},
    joint_effort_limit={".*_hip_joint": 47.4, ".*_thigh_joint": 47.4, ".*_calf_joint": 90.86},
    joint_velocity_limit={".*_hip_joint": 60.2, ".*_thigh_joint": 60.2, ".*_calf_joint": 31.4},
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

_LEGS_ACTUATOR_3X = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    actuator_effort_limit={".*_hip_joint": 71.1, ".*_thigh_joint": 71.1, ".*_calf_joint": 136.29},
    saturation_effort={".*_hip_joint": 71.1, ".*_thigh_joint": 71.1, ".*_calf_joint": 136.29},
    actuator_velocity_limit={".*_hip_joint": 90.3, ".*_thigh_joint": 90.3, ".*_calf_joint": 47.1},
    joint_effort_limit={".*_hip_joint": 71.1, ".*_thigh_joint": 71.1, ".*_calf_joint": 136.29},
    joint_velocity_limit={".*_hip_joint": 90.3, ".*_thigh_joint": 90.3, ".*_calf_joint": 47.1},
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

_LEGS_ACTUATOR_4X = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    actuator_effort_limit={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 181.72},
    saturation_effort={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 181.72},
    actuator_velocity_limit={".*_hip_joint": 120.4, ".*_thigh_joint": 120.4, ".*_calf_joint": 62.8},
    joint_effort_limit={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 181.72},
    joint_velocity_limit={".*_hip_joint": 120.4, ".*_thigh_joint": 120.4, ".*_calf_joint": 62.8},
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

_LEGS_ACTUATOR_4X_CALF_REGEAR = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    actuator_effort_limit={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 121.15},
    saturation_effort={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 121.15},
    actuator_velocity_limit={".*_hip_joint": 120.4, ".*_thigh_joint": 120.4, ".*_calf_joint": 94.2},
    joint_effort_limit={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 121.15},
    joint_velocity_limit={".*_hip_joint": 120.4, ".*_thigh_joint": 120.4, ".*_calf_joint": 94.2},
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

_LEGS_ACTUATOR_4X_CALF_FAST = DCMotorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    actuator_effort_limit={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 181.72},
    saturation_effort={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 181.72},
    actuator_velocity_limit={".*_hip_joint": 120.4, ".*_thigh_joint": 120.4, ".*_calf_joint": 120.4},
    joint_effort_limit={".*_hip_joint": 94.8, ".*_thigh_joint": 94.8, ".*_calf_joint": 181.72},
    joint_velocity_limit={".*_hip_joint": 120.4, ".*_thigh_joint": 120.4, ".*_calf_joint": 120.4},
    stiffness=25.0,
    damping=0.5,
    friction=0.0,
)

_WAIST_ACTUATOR = DCMotorCfg(
    joint_names_expr=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
    actuator_effort_limit=70.0,
    saturation_effort=70.0,
    actuator_velocity_limit=15.0,
    stiffness=400.0,
    damping=20.0,
    friction=0.0,
)

_WAIST_ACTUATOR_IMPLICIT = ImplicitActuatorCfg(
    joint_names_expr=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
    joint_effort_limit=70.0,
    stiffness=400.0,
    damping=20.0,
)

_WAIST_ACTUATOR_SOFT = ImplicitActuatorCfg(
    joint_names_expr=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
    joint_effort_limit=300.0,
    joint_velocity_limit=30.0,
    actuator_velocity_limit=30.0,
    stiffness=200.0,
    damping=4.0,
)

_WAIST_ACTUATOR_SOFT_K100 = ImplicitActuatorCfg(
    joint_names_expr=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
    joint_effort_limit=300.0,
    joint_velocity_limit=30.0,
    actuator_velocity_limit=30.0,
    stiffness=100.0,
    damping=4.0,
)

_WAIST_ACTUATOR_SOFT_K400 = ImplicitActuatorCfg(
    joint_names_expr=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
    joint_effort_limit=300.0,
    joint_velocity_limit=30.0,
    actuator_velocity_limit=30.0,
    stiffness=400.0,
    damping=4.0,
)

_WAIST_ACTUATOR_SOFT_K2000 = ImplicitActuatorCfg(
    joint_names_expr=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
    joint_effort_limit=300.0,
    joint_velocity_limit=30.0,
    actuator_velocity_limit=30.0,
    stiffness=2000.0,
    damping=4.0,
)

ROBOCAT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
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
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": _LEGS_ACTUATOR,
        "waist": _WAIST_ACTUATOR,
    },
)

ROBOCAT_CFG_IMPLICIT = clone(ROBOCAT_CFG)
ROBOCAT_CFG_IMPLICIT.actuators["waist"] = _WAIST_ACTUATOR_IMPLICIT

ROBOCAT_CFG_SOFT = clone(ROBOCAT_CFG_IMPLICIT)
ROBOCAT_CFG_SOFT.actuators["waist"] = _WAIST_ACTUATOR_SOFT

ROBOCAT_CFG_SOFT_LEGS2X = clone(ROBOCAT_CFG_SOFT)
ROBOCAT_CFG_SOFT_LEGS2X.actuators["legs"] = _LEGS_ACTUATOR_2X

ROBOCAT_CFG_SOFT_LEGS3X = clone(ROBOCAT_CFG_SOFT)
ROBOCAT_CFG_SOFT_LEGS3X.actuators["legs"] = _LEGS_ACTUATOR_3X

ROBOCAT_CFG_SOFT_LEGS4X = clone(ROBOCAT_CFG_SOFT)
ROBOCAT_CFG_SOFT_LEGS4X.actuators["legs"] = _LEGS_ACTUATOR_4X

ROBOCAT_CFG_SOFT_LEGS4X_LOOSE = clone(ROBOCAT_CFG_SOFT_LEGS4X)
ROBOCAT_CFG_SOFT_LEGS4X_LOOSE.spawn.usd_path = USD_PATH_LOOSE

ROBOCAT_CFG_SOFT_LEGS4X_LOOSE_CALF_REGEAR = clone(ROBOCAT_CFG_SOFT_LEGS4X_LOOSE)
ROBOCAT_CFG_SOFT_LEGS4X_LOOSE_CALF_REGEAR.actuators["legs"] = _LEGS_ACTUATOR_4X_CALF_REGEAR

ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY = clone(ROBOCAT_CFG_SOFT_LEGS4X_LOOSE)
ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY.spawn.usd_path = USD_PATH_LONGBODY

ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_CALF_REGEAR = clone(ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY)
ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_CALF_REGEAR.actuators["legs"] = _LEGS_ACTUATOR_4X_CALF_REGEAR

ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_LONGCALF = clone(ROBOCAT_CFG_SOFT_LEGS4X_LOOSE)
ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_LONGCALF.spawn.usd_path = USD_PATH_LONGBODY_LONGCALF

ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_LONGCALF2 = clone(ROBOCAT_CFG_SOFT_LEGS4X_LOOSE)
ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_LONGCALF2.spawn.usd_path = USD_PATH_LONGBODY_LONGCALF2

ROBOCAT_CFG_SOFT_LEGS4X_BODY2X = clone(ROBOCAT_CFG_SOFT_LEGS4X)
ROBOCAT_CFG_SOFT_LEGS4X_BODY2X.spawn.usd_path = USD_PATH_BODY2X

ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND = clone(ROBOCAT_CFG_SOFT_LEGS4X)
ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND.spawn.usd_path = USD_PATH_BODY2X_FULLEXTEND

ROBOCAT_CFG_SOFT_LEGS4X_CALFFAST_BODY2X_FULLEXTEND = clone(ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND)
ROBOCAT_CFG_SOFT_LEGS4X_CALFFAST_BODY2X_FULLEXTEND.actuators["legs"] = _LEGS_ACTUATOR_4X_CALF_FAST

ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K100 = clone(ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND)
ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K100.actuators["waist"] = _WAIST_ACTUATOR_SOFT_K100

ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K400 = clone(ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND)
ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K400.actuators["waist"] = _WAIST_ACTUATOR_SOFT_K400

ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K2000 = clone(ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND)
ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K2000.actuators["waist"] = _WAIST_ACTUATOR_SOFT_K2000


@configclass
class RoboCatRewards(UnitreeGo2Rewards):
    """Go2 flat rewards plus a waist-regulation term that keeps the spine near neutral."""

    waist_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["front_roll_joint", "waist_pitch_joint", "waist_yaw_joint", "rear_roll_joint"],
            )
        },
    )


@configclass
class RoboCatFlatEnvCfg(UnitreeGo2FlatEnvCfg):
    """Velocity-tracking environment for RoboCat on flat terrain."""

    rewards: RoboCatRewards = RoboCatRewards()
    waist_action_scale: float = 0.25
    """Action scale applied to the four waist joints (0.0 = PD-locked neutral)."""

    def __post_init__(self):
        super().__post_init__()

        # swap the rigid Go2 base for the RoboCat split-trunk + 4-DOF waist articulation
        self.scene.robot = ROBOCAT_CFG

        # The stock task addresses the single Go2 ``base`` body. RoboCat splits it into two
        # trunks, so retarget every body-name reference to both trunks.
        self.events.add_base_mass.params["asset_cfg"].body_names = ".*_trunk"
        self.events.base_com.params["asset_cfg"].body_names = ".*_trunk"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ".*_trunk"
        self.terminations.base_contact.params["sensor_cfg"].body_names = ".*_trunk"

        # Waist stays in the action space (16-DOF action) so curriculum stages share the same
        # observation/action dimensions and can warm-start one another. A zero waist scale means
        # the PD holds the spine at neutral, effectively a rigid trunk.
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": self.waist_action_scale,
            "waist_pitch_joint": self.waist_action_scale,
            "waist_yaw_joint": self.waist_action_scale,
        }

        # Reward tuning: strongly encourage velocity tracking and stepping over a stationary
        # crouch. These override the Go2-flat weights inherited from the base task.
        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.action_rate_l2.weight = -0.003


@configclass
class RoboCatLongJumpEnvCfg(RoboCatFlatEnvCfg):
    """Single standing long jump: leap forward as far as possible and land upright.

    Uses the soft waist (1x legs, standard limits) so the spine is free to coil and extend
    during the leap. The point of this task is to see whether the waist pitch actually
    participates when the robot must produce a single explosive jump, instead of a steady run.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT
        self.episode_length_s = 1.5

        # Deterministic standing start, no external pushes, no joint randomization.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.4)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": {}, "velocity_range": {}},
        )
        self.events.reset_robot_joints = None

        # High forward command in the gallop's flight regime, so the warm-started gallop
        # policy must accelerate explosively from the standing start (a burst / leap).
        self.commands.base_velocity.ranges.lin_vel_x = (4.0, 5.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.heading_command = False

        # Keep velocity tracking as the "stand + move forward" anchor, but lighter than the
        # steady-run task; the jump/flight rewards then shape the leap on top of it.
        self.rewards.track_lin_vel_xy_exp.weight = 1.0
        self.rewards.track_ang_vel_z_exp.weight = 0.0
        self.rewards.lin_vel_z_l2 = None
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.feet_air_time.weight = 0.3
        self.rewards.waist_deviation_l1.weight = 0.0
        self.rewards.jump_forward = RewTerm(
            func=jump_forward,
            weight=0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.flight = RewTerm(
            func=flight_duration_target,
            weight=1.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "threshold": 1.0,
                "target": 0.08,
                "sigma": 0.05,
            },
        )
        self.rewards.upright = RewTerm(
            func=upright_reward,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Match the gallop's leg scale (0.25) so the warm-started policy transfers cleanly;
        # give the spine a bit more authority for the leap.
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.5,
            "waist_pitch_joint": 0.5,
            "waist_yaw_joint": 0.5,
        }


@configclass
class RoboCatLockedWaistFlatEnvCfg(RoboCatFlatEnvCfg):
    """Stage 1 of the waist curriculum: the spine is held by PD, out of the action space."""

    def __post_init__(self):
        super().__post_init__()
        # Exclude the waist from the action space (12-DOF action, matching the rigid control),
        # so the four spine joints are held at neutral purely by the strong PD. This avoids the
        # dead-action-dimension noise that a zero action scale would introduce.
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        self.actions.joint_pos.scale = 0.25


@configclass
class RoboCatImplicitLockedFlatEnvCfg(RoboCatFlatEnvCfg):
    """Control: the spine uses a solver-implicit actuator and is held out of the action space."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_IMPLICIT
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        self.actions.joint_pos.scale = 0.25


@configclass
class RoboCatImplicitWaistFlatEnvCfg(RoboCatFlatEnvCfg):
    """Stage 2: solver-implicit spine actuator with the spine back in the action space."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_IMPLICIT


@configclass
class RoboCatImplicitWaistFastEnvCfg(RoboCatImplicitWaistFlatEnvCfg):
    """High-speed variant: the longitudinal velocity command range is widened for galloping."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-2.5, 2.5)


@configclass
class RoboCatImplicitWaistSprintEnvCfg(RoboCatImplicitWaistFlatEnvCfg):
    """Sprint variant: trained directly over an extended forward-speed range."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 4.5)


@configclass
class RoboCatImplicitWaistMaxSpeedEnvCfg(RoboCatImplicitWaistFlatEnvCfg):
    """Max-speed variant: trained in a narrow band centred on 5 m/s."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (4.5, 5.5)


@configclass
class RoboCatBoundEnvCfg(RoboCatImplicitWaistFlatEnvCfg):
    """High-speed variant that rewards a cat-like bound gait (front/rear pair synchrony)."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-2.5, 2.5)
        self.rewards.bound_gait = RewTerm(
            func=bound_gait_reward,
            weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Relax the waist penalty so the spine can flex with the bound gait.
        self.rewards.waist_deviation_l1.weight = -0.5


@configclass
class RoboCatBound34EnvCfg(RoboCatBoundEnvCfg):
    """Bound reward over the 3.0-4.0 m/s speed band."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (3.0, 4.0)


@configclass
class RoboCatBound45EnvCfg(RoboCatBoundEnvCfg):
    """Bound reward over the 4.0-5.0 m/s speed band."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (4.0, 5.0)


@configclass
class RoboCatBound56EnvCfg(RoboCatBoundEnvCfg):
    """Bound reward over the 5.0-6.0 m/s speed band."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (5.0, 6.0)


@configclass
class RoboCatAirRightingEnvCfg(RoboCatImplicitWaistFlatEnvCfg):
    """Air-righting task: dropped inverted in mid-air, must reorient to land upright.

    No external force/torque is applied during flight, so the only way to reorient is
    through internal joint motion (waist + legs) while conserving angular momentum.
    """

    tilt_range: tuple[float, float] = (3.14, 3.14)
    """Roll tilt range (rad) of the initial orientation. pi = fully supine."""

    def __post_init__(self):
        super().__post_init__()

        # Short flight + landing settle window.
        self.episode_length_s = 1.5

        # Spawn high in the air; the reset event randomizes the orientation.
        self.scene.robot.init_state.pos = (0.0, 0.0, 1.5)
        # Start from a symmetric, slightly tucked pose so the mass distribution is
        # balanced about the sagittal plane (minimizes spurious free-fall pitch).
        self.scene.robot.init_state.joint_pos = {
            ".*L_hip_joint": 0.0,
            ".*R_hip_joint": 0.0,
            ".*_thigh_joint": 0.5,
            ".*_calf_joint": -1.0,
            ".*_roll_joint": 0.0,
            ".*_pitch_joint": 0.0,
            ".*_yaw_joint": 0.0,
        }

        # No external wrench and no interval pushes: angular momentum must be conserved.
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"roll": self.tilt_range, "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)},
                "velocity_range": {},
            },
        )
        self.events.reset_robot_joints = None

        # Observations: drop the velocity command (no locomotion command in flight).
        self.observations.policy.velocity_commands = None

        # Rewards: replace locomotion tracking with upright + trunk-contact penalty.
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.feet_air_time = None
        self.rewards.lin_vel_z_l2 = None
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.dof_acc_l2 = None
        self.rewards.base_height_l2 = None
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.waist_deviation_l1.weight = 0.0
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.upright = RewTerm(
            func=upright_reward,
            weight=1.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_trunk"), "threshold": 1.0},
        )
        self.rewards.landing = RewTerm(
            func=landing_bonus,
            weight=3.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Let the episode run to timeout so the landing outcome is fully observed.
        self.terminations.base_contact = None
        # Give the policy full joint authority: waist needs its whole ±1.2 rad, legs
        # need room to tuck/extend to change the moment of inertia.
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.5,
            ".*_thigh_joint": 1.0,
            ".*_calf_joint": 1.0,
            ".*_roll_joint": 1.2,
            "waist_pitch_joint": 1.2,
            "waist_yaw_joint": 1.2,
        }


@configclass
class RoboCatAirRightingS1EnvCfg(RoboCatAirRightingEnvCfg):
    """Stage 1: shallow inversion, less than 90 degrees of roll."""

    tilt_range = (0.52, 1.57)


@configclass
class RoboCatAirRightingS2EnvCfg(RoboCatAirRightingEnvCfg):
    """Stage 2: deep inversion, more than 90 degrees of roll."""

    tilt_range = (1.57, 2.79)


@configclass
class RoboCatAirRightingS3EnvCfg(RoboCatAirRightingEnvCfg):
    """Stage 3: fully supine (180 degrees)."""

    tilt_range = (3.14, 3.14)


@configclass
class RoboCatAirRightingSO3EnvCfg(RoboCatAirRightingEnvCfg):
    """Air-righting from a fully random SO(3) initial orientation."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_with_random_orientation,
            mode="reset",
            params={"pose_range": {}, "velocity_range": {}},
        )


@configclass
class RoboCatAirRightingNoRollEnvCfg(RoboCatAirRightingSO3EnvCfg):
    """SO(3) air-righting with the two roll axes locked out of the action space.

    Only waist pitch/yaw plus the legs remain controllable, forcing the policy
    toward the cat-like bend-and-twist instead of a simple roll.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.joint_names = [
            ".*_hip_joint",
            ".*_thigh_joint",
            ".*_calf_joint",
            "waist_pitch_joint",
            "waist_yaw_joint",
        ]
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.5,
            ".*_thigh_joint": 1.0,
            ".*_calf_joint": 1.0,
            "waist_pitch_joint": 1.2,
            "waist_yaw_joint": 1.2,
        }


@configclass
class RoboCatGallopEnvCfg(RoboCatImplicitWaistFlatEnvCfg):
    """High-speed gallop discovery: soft waist + mild flight reward + high speed band.

    No explicit gait-shaping term: the gallop is left to emerge from the high speed
    command, because a trot or bound cannot sustain it (the bound ceiling is ~3.5 m/s
    and the leg-motor ceiling is ~4.4-5.2 m/s). The speed-gated flight reward keeps a
    flight phase present without over-rewarding air time.
    """

    speed_band: tuple[float, float] = (4.0, 6.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        self.rewards.flight = RewTerm(
            func=flight_duration_target,
            weight=1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "threshold": 1.0},
        )
        # Let the soft spine flex freely: no neutral-pose penalty in the gallop task.
        self.rewards.waist_deviation_l1.weight = 0.0


@configclass
class RoboCatGallop35EnvCfg(RoboCatGallopEnvCfg):
    """Gallop emergence over the clean 3.5-5.0 m/s band (above bound, below leg ceiling)."""

    speed_band = (3.5, 5.0)


@configclass
class RoboCatMocapGallopEnvCfg(RoboCatGallopEnvCfg):
    """Mocap-imitation gallop: track the Kine2Go dog-run foot pattern with a free spine.

    The replay clock advances the reference at its natural cadence while the policy tracks
    the de-meaned, trunk-local foot trajectory. The four waist joints stay in the action
    space but are not part of the tracking target, so any spine motion the policy discovers
    is its own choice -- which is exactly the quantity we want to measure.
    """

    mocap_reference_file: str = r"D:\IsaacLabRL\workspace\robocat\mocap\ai4_dog_run_02_ref.npz"
    reference_body: str = "front_trunk"
    foot_names: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
    mocap_time_scale: float = 1.0
    """Replay-clock speed multiplier (1.0 = natural dog cadence, ~1.57 = RoboCat gallop cadence)."""
    waist_pitch_gain: float = 1.0
    """Gain mapping the dog's trunk pitch onto the RoboCat waist pitch."""

    def __post_init__(self):
        super().__post_init__()

        # Command band matched to the reference clip (mean 2.48, max 3.38 m/s).
        self.commands.base_velocity.ranges.lin_vel_x = (2.0, 3.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.heading_command = False

        # The imitation anchor: match the dog-run foot pattern (de-meaned, trunk-local).
        self.rewards.mocap_foot_track = RewTerm(func=mocap_foot_track, weight=4.0)
        # Phase-aligned flight: lift all four feet exactly where the reference does.
        self.rewards.mocap_flight_track = RewTerm(func=mocap_flight_track, weight=3.0)
        # Keep a strong velocity anchor: the exp kernel is flat far from the target, and a
        # weak anchor lets a from-scratch policy settle into the stand-still optimum.
        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        # Spine is already unpenalized in the gallop base class; make that explicit.
        self.rewards.waist_deviation_l1.weight = 0.0
        # The foot tracker now preserves vertical lift, so the flight phase is observable
        # through it; strengthen the explicit flight bonus and let the trunk settle to the
        # reference foot height instead of pinning it at the standing height.
        self.rewards.flight.weight = 2.0
        self.rewards.base_height_l2.weight = 0.0


@configclass
class RoboCatMocapSpineEnvCfg(RoboCatMocapGallopEnvCfg):
    """Explicit-spine gallop: drive the waist pitch with the dog's spine-driven trunk pitch.

    Runs in RoboCat's natural gallop band (4-6 m/s) with the dog reference replayed at the
    matching cadence, and rewards the waist pitch for following the reference trunk pitch.
    The foot-pattern reward is dropped to isolate the spine's contribution.
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (4.0, 6.0)
        self.mocap_time_scale = 1.57  # 2.36 Hz dog -> ~3.7 Hz RoboCat gallop cadence
        self.waist_pitch_gain = 1.5

        # Drop the foot-pattern imitation: this experiment isolates the spine.
        self.rewards.mocap_foot_track = None
        self.rewards.mocap_flight_track = None
        self.rewards.mocap_waist_pitch_track = RewTerm(func=mocap_waist_pitch_track, weight=4.0)
        # At 4-6 m/s the flight phase emerges naturally; keep a mild nudge.
        self.rewards.flight.weight = 1.0

        # NOTE: the phase / reference-target observations are intentionally omitted so the
        # observation dimension matches the earlier gallop policies and the run can be
        # warm-started. The mocap reward still reaches the policy through the reward signal.


@configclass
class RoboCatMocapCheetahSpineEnvCfg(RoboCatMocapSpineEnvCfg):
    """Full cheetah retargeting: foot pattern + spine flexion, phase-consistent.

    The cheetah spine flexes 0-36 deg (~2-4 Hz) during a gallop; its cadence is close to
    RoboCat's gallop cadence (~3.7 Hz), so the reference is replayed at natural speed. Both
    the foot pattern and the waist pitch are tracked so the legs and spine stay coupled.
    """

    def __post_init__(self):
        super().__post_init__()
        self.mocap_reference_file = r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_ref.npz"
        self.mocap_time_scale = 1.0  # cheetah gallop cadence ~ RoboCat gallop cadence
        self.waist_pitch_gain = 1.0  # waist pitch follows the cheetah flexion (~±18 deg peak)

        # Re-enable the foot-pattern tracker (dropped in the spine-only parent) so the legs
        # and spine stay phase-consistent, and rebalance so no single term destroys the gallop.
        # NOTE: the cheetah foot pattern (11 m/s, ~2x stride) does not match RoboCat's
        # 4-6 m/s gallop, so it is dropped here; the spine and the position-based flight
        # reward are the coupled signals that remain.
        self.rewards.mocap_foot_track = None
        self.rewards.mocap_waist_pitch_track.weight = 2.0
        # Replace the contact-based flight reward (polluted by self-collision) with a
        # position-based one that keeps a real gradient during a gallop.
        self.rewards.flight = RewTerm(func=flight_pos_reward, weight=3.0)


@configclass
class RoboCatMocapCheetahSpineLegs4xLooseEnvCfg(RoboCatMocapCheetahSpineEnvCfg):
    """Cheetah spine retargeting on 4x legs with loosened joint limits, for top-speed probing."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE
        self.commands.base_velocity.ranges.lin_vel_x = (6.0, 8.0)


@configclass
class RoboCatMocapCheetahSpineLegs4xEnvCfg(RoboCatMocapCheetahSpineEnvCfg):
    """Cheetah spine retargeting on 4x legs with standard joint limits."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X
        self.commands.base_velocity.ranges.lin_vel_x = (5.0, 7.0)


@configclass
class RoboCatMocapCheetahBody2xEnvCfg(RoboCatMocapCheetahSpineEnvCfg):
    """Full cheetah retargeting on the 2x-body, loose-limit, 4x-torque robot."""

    speed_band: tuple[float, float] = (6.0, 9.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        # With the longer body the cheetah foot pattern is roughly in scale again,
        # so re-enable the foot tracker alongside the spine and flight.
        self.rewards.mocap_foot_track = RewTerm(func=mocap_foot_track, weight=3.0)


@configclass
class RoboCatMocapCheetahBody2xStage1EnvCfg(RoboCatMocapCheetahBody2xEnvCfg):
    """Stage 1: stabilize the 2x body at a reachable speed before ramping up."""

    speed_band = (4.0, 6.0)


@configclass
class RoboCatMocapCheetahBody2xFullextendEnvCfg(RoboCatMocapCheetahBody2xEnvCfg):
    """2x body with fully-extendable knees, on a higher speed band."""

    speed_band = (8.0, 11.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND
        self.rewards.rear_extension = None


@configclass
class RoboCatMocapCheetahBody2xFullextendCalfFastEnvCfg(RoboCatMocapCheetahBody2xEnvCfg):
    """2x body + full extension + fast calves, on the 9-11 m/s band."""

    speed_band = (8.0, 11.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_CALFFAST_BODY2X_FULLEXTEND


@configclass
class RoboCatMocapCheetahBody2xFullextendK100EnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Waist stiffness sweep: k_w = 100 N m/rad (soft)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K100


@configclass
class RoboCatMocapCheetahBody2xFullextendK400EnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Waist stiffness sweep: k_w = 400 N m/rad (stiff)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K400


@configclass
class RoboCatMocapCheetahBody2xFullextendK2000EnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Waist stiffness: k_w = 2000 N m/rad (near-rigid soft-lock robustness check)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND_K2000


@configclass
class RoboCatMocapCheetahBody2xFullextendLockedK2000EnvCfg(RoboCatMocapCheetahBody2xFullextendK2000EnvCfg):
    """Fully soft-locked waist at k_w = 2000 N m/rad: does full lock still collapse?"""

    def __post_init__(self):
        super().__post_init__()
        self.waist_action_scale = 0.0
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapCheetahBody2xNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xEnvCfg):
    """Reward-decoupling control (stage 1): mainline stage-1 band without the waist-pitch
    imitation reward."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Reward-decoupling control (stage 2): mainline stage-2 band without the waist-pitch
    imitation reward."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendH040EnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """2x body + full extension with a 0.4 m target trunk height."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_height_l2.weight = -10.0


@configclass
class RoboCatMocapCheetahBody2xFullextendLockedEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Soft-locked waist ablation of the mainline fullextend running task (8-11 m/s).

    Keeps the full mainline reward set (cheetah spine reference, foot pattern and flight)
    but zeroes the waist action scale so the strong PD holds the spine at neutral. The
    soft-locked arm therefore cannot earn the spine-tracking reward and must find the best
    leg-only gallop at top speed, isolating the waist's contribution to straight-line speed.
    """

    def __post_init__(self):
        super().__post_init__()
        self.waist_action_scale = 0.0
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendLockPitchEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-DOF waist ablation: pitch locked, roll and yaw free."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.25,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.25,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendLockRollEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-DOF waist ablation: roll locked, pitch and yaw free."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.25,
            "waist_yaw_joint": 0.25,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendLockYawEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-DOF waist ablation: yaw locked, pitch and roll free."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.25,
            "waist_pitch_joint": 0.25,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyPitchEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Two-locked waist ablation: only pitch free (roll and yaw locked)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.25,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyRollEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Two-locked waist ablation: only roll free (pitch and yaw locked)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.25,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyYawEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Two-locked waist ablation: only yaw free (pitch and roll locked)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.25,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyRollNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendOnlyRollEnvCfg):
    """Reward-decoupling control: only-roll arm without the unreachable waist-pitch reward.

    Pitch and yaw stay locked and the waist-pitch imitation term is removed, so this arm
    differs from the mainline only-roll arm only by the absence of a reward it could never earn.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyYawNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendOnlyYawEnvCfg):
    """Reward-decoupling control: only-yaw arm without the unreachable waist-pitch reward."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyPitchNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendOnlyPitchEnvCfg):
    """Reward-decoupling control: only-pitch arm without the waist-pitch reward.

    Roll and yaw stay locked, pitch stays free, and the waist-pitch imitation term is removed,
    so this arm is the channel-symmetric counterpart to the only-roll/only-yaw no-pitch-reward
    controls. It tests whether only-pitch's retraining advantage survives once it can no longer
    earn the spine-tracking reward (reviewer 8, issue 2).
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendLockPitchNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendLockPitchEnvCfg):
    """Reward-decoupling control: lock-pitch arm without the (already unreachable) waist-pitch reward."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendLockRollNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendLockRollEnvCfg):
    """Reward-decoupling control: lock-roll arm without the waist-pitch reward it could otherwise earn."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendLockYawNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendLockYawEnvCfg):
    """Reward-decoupling control: lock-yaw arm without the waist-pitch reward it could otherwise earn."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendLockedNoPitchRewEnvCfg(RoboCatMocapCheetahBody2xFullextendLockedEnvCfg):
    """Reward-decoupling control: fully locked arm without the (already unreachable) waist-pitch reward."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapCheetahBody2xFullextendLowBandEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Low-speed flexible arm (3-4 m/s) trained from scratch for the same-workpoint CoT
    comparison against the fully locked waist (reviewer 8, issue 8)."""

    speed_band = (3.0, 4.0)


@configclass
class RoboCatMocapCheetahBody2xFullextendLockFrontRollEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-joint roll ablation: front_roll locked, rear_roll + pitch + yaw free."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            "front_roll_joint": 0.0,
            "rear_roll_joint": 0.25,
            "waist_pitch_joint": 0.25,
            "waist_yaw_joint": 0.25,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendLockRearRollEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-joint roll ablation: rear_roll locked, front_roll + pitch + yaw free."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            "front_roll_joint": 0.25,
            "rear_roll_joint": 0.0,
            "waist_pitch_joint": 0.25,
            "waist_yaw_joint": 0.25,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyFrontRollEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-joint roll ablation: only front_roll free (rear_roll + pitch + yaw locked)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            "front_roll_joint": 0.25,
            "rear_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapCheetahBody2xFullextendOnlyRearRollEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Single-joint roll ablation: only rear_roll free (front_roll + pitch + yaw locked)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            "front_roll_joint": 0.0,
            "rear_roll_joint": 0.25,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatMocapFootBody2xFullextendEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Foot-pattern-only mocap running ablation on the 2x-body robot, 6-8 m/s.

    Drops the cheetah spine/waist-pitch reference so the flexible arm and the rigid arm
    differ only by the four waist degrees of freedom themselves. The foot-pattern tracker
    (with its linear speed gate) and the position-based flight reward are the shared
    locomotion-shaping signals that pull the policy out of the standing local optimum.
    """

    speed_band = (6.0, 8.0)

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        self.rewards.mocap_waist_pitch_track = None


@configclass
class RoboCatMocapFootBody2xFullextendStage0EnvCfg(RoboCatMocapFootBody2xFullextendEnvCfg):
    """Foot-pattern-only mocap at 0-4 m/s: break out of the standing local optimum first.

    From-zero high-speed training collapses into a prone/standing local optimum because the
    speed-gated mocap terms give no gradient at vx ~ 0. Starting on a zero-speed band keeps
    the exponential velocity kernel on-gradient so the policy learns to move before we ramp
    the band up to running speeds.
    """

    speed_band = (0.0, 4.0)


@configclass
class RoboCatMocapFootBody2xFullextendHighEnvCfg(RoboCatMocapFootBody2xFullextendEnvCfg):
    """Foot-pattern-only mocap running at the headline 8-11 m/s band.

    Matched to the rigid high-speed arm: same foot-pattern + flight reward, no waist-pitch
    reference, so the flexible and rigid arms differ only by the waist degrees of freedom.
    """

    speed_band = (8.0, 11.0)


@configclass
class RoboCatMocapFootBody2xFullextendLockedEnvCfg(RoboCatMocapFootBody2xFullextendEnvCfg):
    """Soft-locked waist ablation: same foot-pattern task, waist action scale zeroed.

    The waist stays in the 16-DOF action space (so the policy can be warm-started from the
    16-DOF mainline) but its action scale is zero, so the strong PD holds the spine at
    neutral and the trunk behaves like a rigid body. The flexible and soft-locked arms
    therefore share the same body, rewards and warm-start and differ only by waist motion.
    """

    def __post_init__(self):
        super().__post_init__()
        self.waist_action_scale = 0.0
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatTurnFlexEnvCfg(RoboCatFlatEnvCfg):
    """Turning mobility: track forward speed + yaw rate with a free waist."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND
        self.commands.base_velocity.ranges.lin_vel_x = (3.0, 5.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-2.5, 2.5)
        self.commands.base_velocity.heading_command = False
        # Keep the waist action scale matching the running policy for a clean warm-start.
        self.waist_action_scale = 0.25
        self.rewards.waist_deviation_l1.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = 2.0


@configclass
class RoboCatTurnRigidEnvCfg(RoboCatTurnFlexEnvCfg):
    """Turning mobility with the waist locked out of the action space (rigid ablation)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        self.actions.joint_pos.scale = 0.25


@configclass
class RoboCatTurnSoftLockedEnvCfg(RoboCatTurnFlexEnvCfg):
    """Turning mobility with the waist soft-locked (16-DOF action, zero waist scale).

    Matches the straight-line ablation's soft-lock protocol: the waist stays in the action
    space so the policy can warm-start from the flexible running policy, but its action scale
    is zero so the strong PD holds the spine at neutral. This keeps the flexible and locked
    arms identical except for the four waist degrees of freedom themselves.
    """

    def __post_init__(self):
        super().__post_init__()
        self.waist_action_scale = 0.0
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            ".*_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }


@configclass
class RoboCatGallop4555EnvCfg(RoboCatGallopEnvCfg):
    """Gallop emergence over the high 4.0-5.5 m/s band."""

    speed_band = (4.0, 5.5)


@configclass
class RoboCatGallop57EnvCfg(RoboCatGallopEnvCfg):
    """Gallop ceiling push over the 5.0-7.0 m/s band."""

    speed_band = (5.0, 7.0)


@configclass
class RoboCatGallopLegs2xEnvCfg(RoboCatGallopEnvCfg):
    """Gallop with 2x leg torque/velocity limits, to probe the speed ceiling on stronger legs."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS2X


@configclass
class RoboCatGallopLegs3xEnvCfg(RoboCatGallopEnvCfg):
    """Gallop with 3x leg torque/velocity limits."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS3X


@configclass
class RoboCatGallopLegs4xEnvCfg(RoboCatGallopEnvCfg):
    """Gallop with 4x leg torque/velocity limits."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X


@configclass
class RoboCatGallopLockedEnvCfg(RoboCatGallopEnvCfg):
    """16-dim action-space control: waist PD-locked, legs only, matched to the 12-dim rigid arm."""

    waist_action_scale: float = 0.0


@configclass
class RoboCatGallopLegs2xLockedEnvCfg(RoboCatGallopLegs2xEnvCfg):
    """16-dim action-space control at 2x legs."""

    waist_action_scale: float = 0.0


@configclass
class RoboCatGallopLegs3xLockedEnvCfg(RoboCatGallopLegs3xEnvCfg):
    """16-dim action-space control at 3x legs."""

    waist_action_scale: float = 0.0


@configclass
class RoboCatGallopLegs4xLockedEnvCfg(RoboCatGallopLegs4xEnvCfg):
    """16-dim action-space control at 4x legs."""

    waist_action_scale: float = 0.0


@configclass
class RoboCatGallopLockedRigidRewardEnvCfg(RoboCatGallopLockedEnvCfg):
    """16-dim locked waist with the rigid arm's reward (no flight term), matched to RigidGallop46."""

    def __post_init__(self):
        super().__post_init__()
        # The 12-dim rigid gallop arm has no flight reward; remove it here so the only
        # difference from the rigid arm is the presence of the frozen waist joints.
        self.rewards.flight = None


@configclass
class RoboCatGallopLegs2xLockedRigidRewardEnvCfg(RoboCatGallopLegs2xLockedEnvCfg):
    """16-dim locked waist with the rigid 2x reward (no flight term)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.flight = None


@configclass
class RoboCatGallopLegs3xLockedRigidRewardEnvCfg(RoboCatGallopLegs3xLockedEnvCfg):
    """16-dim locked waist with the rigid 3x reward (no flight term)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.flight = None


@configclass
class RoboCatGallopLegs4xLockedRigidRewardEnvCfg(RoboCatGallopLegs4xLockedEnvCfg):
    """16-dim locked waist with the rigid 4x reward (no flight term)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.flight = None


@configclass
class RoboCatGallopLegs4xLoose46EnvCfg(RoboCatGallopLegs4xEnvCfg):
    """Gallop with 4x legs, loosened limits, over the 4-6 m/s band.

    Curriculum stage 1 for self-collision: learn a physically valid (non-foot-crossing)
    high-torque gait at a safe speed before pushing the 6-9 m/s band.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE


@configclass
class RoboCatGallopLegs4xLoose68EnvCfg(RoboCatGallopLegs4xEnvCfg):
    """Gallop with 4x legs, loosened limits, over the 6-8 m/s band.

    Curriculum stage 2 (narrow): extend the valid self-collision gait from 4-6 to a
    reachable high-speed band without the unreachable 8-9 m/s segment that destabilized
    the 6-9 band.
    """

    speed_band = (6.0, 8.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE


@configclass
class RoboCatGallopLegs4xLoose68CalfRegearEnvCfg(RoboCatGallopLegs4xLoose68EnvCfg):
    """6-8 m/s band with the calf re-geared to 2/3 (torque down, speed up).

    Relieves the calf angular-velocity wall by shifting the knee actuator's torque-speed
    tradeoff toward speed at constant mechanical power: torque 181.72 -> 121.15 N m,
    velocity 62.8 -> 94.2 rad/s.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE_CALF_REGEAR


@configclass
class RoboCatGallopLegs4xLongbody68EnvCfg(RoboCatGallopLegs4xLoose68EnvCfg):
    """6-8 m/s band with the body lengthened (hips at x=+-0.30, separation 0.60 m).

    Relieves the same-side foot-crossing wall by moving the front/rear hips apart in x,
    so the front and rear feet no longer overlap fore-aft during the pronk stride.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY


@configclass
class RoboCatGallopLegs4xLongbody68CalfRegearEnvCfg(RoboCatGallopLegs4xLongbody68EnvCfg):
    """6-8 m/s band, long body + calf re-geared to 2/3 (torque down, speed up).

    With the foot-crossing wall removed, the calf velocity (62.8 rad/s) becomes the
    binding constraint; re-gearing the calf to 94.2 rad/s should now translate into speed.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_CALF_REGEAR


@configclass
class RoboCatGallopLegs4xLongbodyLongcalf68EnvCfg(RoboCatGallopLegs4xLoose68EnvCfg):
    """6-8 m/s band, long body + longer calf lever arm (foot 0.213 -> 0.30 m).

    Converts the calf's unused torque headroom into foot speed by lengthening the knee-to-foot
    lever arm, without reducing the torque limit (unlike re-gearing).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_LONGCALF


@configclass
class RoboCatGallopLegs4xLongbodyLongcalf2_810EnvCfg(RoboCatGallopLegs4xEnvCfg):
    """8-10 m/s band, long body + 0.40 m calf lever arm.

    Stage 2 of the lever-arm push: lengthen the knee-to-foot arm to 0.40 m to keep converting
    calf torque headroom into foot speed, and move the training band up to the current ceiling.
    """

    speed_band = (8.0, 10.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LONGBODY_LONGCALF2


@configclass
class RoboCatGallopLegs4xLoose79EnvCfg(RoboCatGallopLegs4xEnvCfg):
    """Gallop with 4x legs, loosened limits, over the 7-9 m/s band.

    Curriculum stage 3: push past the ~7.7 m/s extrapolated ceiling of the 6-8 policy,
    warm-started from it so the 9 m/s top is now only a small reach beyond current speed.
    """

    speed_band = (7.0, 9.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE


@configclass
class RoboCatGallopLegs4xLoose69EnvCfg(RoboCatGallopEnvCfg):
    """Gallop with 4x legs, loosened joint position limits, over the 6-9 m/s band."""

    speed_band = (6.0, 9.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE


@configclass
class RoboCatGallopLegs4xLoose710EnvCfg(RoboCatGallopEnvCfg):
    """Gallop with 4x legs, loosened limits, over the 7-10 m/s band."""

    speed_band = (7.0, 10.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_LOOSE


@configclass
class RoboCatGallopLegs4xLoose69RebalanceEnvCfg(RoboCatGallopLegs4xLoose69EnvCfg):
    """Rebalance foot-speed production: penalize calf velocity, reward trunk pitch amplitude.

    The calf sits at its velocity limit while the thigh and trunk pitch retain headroom.
    This variant forces the policy to shift foot-speed production onto the thigh and the
    trunk pitch (in phase with the leg sweep) instead of cranking the saturated calf.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.thigh_swing = RewTerm(
            func=thigh_swing,
            weight=0.3,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.spine_flexion = RewTerm(
            func=spine_flexion,
            weight=0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class RoboCatGallopFlexEnvCfg(RoboCatGallopEnvCfg):
    """Gallop discovery with an explicit reward for dynamic spinal flexion.

    Diagnostic variant: force larger waist-pitch oscillation to observe whether deeper
    spinal flexion helps or hurts speed / cost of transport / stability.
    """

    spine_flexion_weight: float = 3.0
    trunk_roll_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.spine_flexion = RewTerm(
            func=spine_flexion,
            weight=self.spine_flexion_weight,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.trunk_roll = RewTerm(
            func=trunk_roll,
            weight=self.trunk_roll_weight,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class RoboCatGallopBody2xFullextendEnvCfg(RoboCatGallopEnvCfg):
    """Straight-line running ablation on the 2x-body, fully-extendable robot, 6-8 m/s.

    Same legs, masses and speed band as the rigid counterpart, with the waist free in the
    action space. This is the flexible arm of the running ablation: only the waist (and its
    regulation term) differ from the rigid variant.
    """

    speed_band = (6.0, 8.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOCAT_CFG_SOFT_LEGS4X_BODY2X_FULLEXTEND
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        # Forward-only locomotion: zero yaw command so the policy cannot earn the yaw
        # tracking reward by spinning in place instead of running forward.
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)


@configclass
class RoboCatGallopBody2xFullextendStage1EnvCfg(RoboCatGallopBody2xFullextendEnvCfg):
    """Curriculum stage 1 for the flexible running ablation: learn to run at 4-6 m/s."""

    speed_band = (4.0, 6.0)


@configclass
class RoboCatGallopBody2xFullextendStage0EnvCfg(RoboCatGallopBody2xFullextendEnvCfg):
    """Curriculum stage 0 for the flexible running ablation: learn to move at 0-4 m/s.

    Starting from a zero-speed band keeps the exp velocity kernel on-gradient so the
    policy can break out of the standing/spinning local optimum before we warm-start
    it up to the running bands.
    """

    speed_band = (0.0, 4.0)
