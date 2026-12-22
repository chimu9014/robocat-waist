"""Rigid-trunk control experiment for RoboCat.

Same legs, masses and flat-terrain task as the flexible RoboCat, but the four waist
joints are fixed in the URDF so the front/rear trunks form a single rigid body. Used
to determine whether the flexible waist is the reason locomotion does not emerge.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import clone, configclass
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.core.velocity import mdp

from .env_cfg import (
    _LEGS_ACTUATOR,
    _LEGS_ACTUATOR_2X,
    _LEGS_ACTUATOR_3X,
    _LEGS_ACTUATOR_4X,
    RoboCatMocapCheetahBody2xFullextendEnvCfg,
    RoboCatMocapCheetahSpineEnvCfg,
    flight_duration_target,
    landing_bonus,
    upright_reward,
)
from .gaits import bound_gait_reward
from .mocap_env import mocap_base_pitch_track

RIGID_USD_PATH = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_rigid\robocat_rigid.usda"
RIGID_USD_PATH_LOOSE = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_rigid_looselimits\robocat_rigid_looselimits.usda"
RIGID_USD_PATH_BODY2X_FULLEXTEND = r"D:\IsaacLabRL\workspace\robocat\model\isaac\robocat_body2x_fullextend_rigid\robocat_body2x_fullextend_rigid.usda"

RIGID_ROBOCAT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=RIGID_USD_PATH,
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
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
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
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={"legs": _LEGS_ACTUATOR},
)

RIGID_ROBOCAT_CFG_LEGS2X = clone(RIGID_ROBOCAT_CFG)
RIGID_ROBOCAT_CFG_LEGS2X.actuators["legs"] = _LEGS_ACTUATOR_2X

RIGID_ROBOCAT_CFG_LEGS3X = clone(RIGID_ROBOCAT_CFG)
RIGID_ROBOCAT_CFG_LEGS3X.actuators["legs"] = _LEGS_ACTUATOR_3X

RIGID_ROBOCAT_CFG_LEGS4X = clone(RIGID_ROBOCAT_CFG)
RIGID_ROBOCAT_CFG_LEGS4X.actuators["legs"] = _LEGS_ACTUATOR_4X

RIGID_ROBOCAT_CFG_LOOSE_LEGS4X = clone(RIGID_ROBOCAT_CFG_LEGS4X)
RIGID_ROBOCAT_CFG_LOOSE_LEGS4X.spawn.usd_path = RIGID_USD_PATH_LOOSE

RIGID_ROBOCAT_CFG_BODY2X_FULLEXTEND = clone(RIGID_ROBOCAT_CFG_LEGS4X)
RIGID_ROBOCAT_CFG_BODY2X_FULLEXTEND.spawn.usd_path = RIGID_USD_PATH_BODY2X_FULLEXTEND


@configclass
class RoboCatRigidFlatEnvCfg(UnitreeGo2FlatEnvCfg):
    """Velocity-tracking environment for the rigid-trunk RoboCat on flat terrain."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = RIGID_ROBOCAT_CFG

        # Retarget the single Go2 ``base`` body reference to the split (now rigidly
        # joined) trunk bodies.
        self.events.add_base_mass.params["asset_cfg"].body_names = ".*_trunk"
        self.events.base_com.params["asset_cfg"].body_names = ".*_trunk"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ".*_trunk"
        self.terminations.base_contact.params["sensor_cfg"].body_names = ".*_trunk"

        # Match the flexible RoboCat's base-reward tuning so the two variants are
        # a fair A/B: only the waist (and its regulation term) differ between them.
        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.action_rate_l2.weight = -0.003


@configclass
class RoboCatRigidFastEnvCfg(RoboCatRigidFlatEnvCfg):
    """High-speed variant of the rigid-trunk control."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-2.5, 2.5)


@configclass
class RoboCatRigidSprintEnvCfg(RoboCatRigidFastEnvCfg):
    """Sprint variant of the rigid-trunk control, matched to the flexible sprint."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 4.5)


@configclass
class RoboCatRigidMaxSpeedEnvCfg(RoboCatRigidFastEnvCfg):
    """Max-speed variant of the rigid-trunk control, matched to the flexible variant."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (4.5, 5.5)


@configclass
class RoboCatRigidGallop46EnvCfg(RoboCatRigidSprintEnvCfg):
    """Rigid-trunk control trained over the 4-6 m/s band, matched to the soft gallop."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (4.0, 6.0)


@configclass
class RoboCatRigidGallop46Legs2xEnvCfg(RoboCatRigidGallop46EnvCfg):
    """Rigid-trunk control with 2x leg torque/velocity, matched to the soft 2x gallop."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG_LEGS2X


@configclass
class RoboCatRigidGallop46Legs3xEnvCfg(RoboCatRigidGallop46EnvCfg):
    """Rigid-trunk control with 3x leg torque/velocity, matched to the soft 3x gallop."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG_LEGS3X


@configclass
class RoboCatRigidGallop46Legs4xEnvCfg(RoboCatRigidGallop46EnvCfg):
    """Rigid-trunk control with 4x leg torque/velocity, matched to the soft 4x gallop."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG_LEGS4X


@configclass
class RoboCatRigidGallop46LooseEnvCfg(RoboCatRigidGallop46EnvCfg):
    """Rigid-trunk control with loosened limits + 4x legs, over the 6-8 m/s band."""

    speed_band = (6.0, 8.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG_LOOSE_LEGS4X
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band


@configclass
class RoboCatRigidGallopBody2xFullextendEnvCfg(RoboCatRigidGallop46EnvCfg):
    """Rigid-trunk straight-line running ablation on the 2x-body robot, 6-8 m/s.

    Matched to ``RoboCatGallopBody2xFullextendEnvCfg``: same legs, masses, speed band and
    flight reward, with the four waist joints fixed in the URDF. Only the waist (and its
    regulation term) differ from the flexible arm.
    """

    speed_band = (6.0, 8.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG_BODY2X_FULLEXTEND
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        # Forward-only locomotion: zero yaw command so the policy cannot earn the yaw
        # tracking reward by spinning in place instead of running forward.
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        # Match the flexible gallop arm: a speed-gated flight reward of the same weight.
        self.rewards.flight = RewTerm(
            func=flight_duration_target,
            weight=1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "threshold": 1.0},
        )


@configclass
class RoboCatRigidGallopBody2xFullextendStage1EnvCfg(RoboCatRigidGallopBody2xFullextendEnvCfg):
    """Curriculum stage 1 for the rigid running ablation: learn to run at 4-6 m/s."""

    speed_band = (4.0, 6.0)


@configclass
class RoboCatRigidGallopBody2xFullextendStage0EnvCfg(RoboCatRigidGallopBody2xFullextendEnvCfg):
    """Curriculum stage 0 for the rigid running ablation: learn to move at 0-4 m/s."""

    speed_band = (0.0, 4.0)


@configclass
class RoboCatRigidMocapFootBody2xFullextendEnvCfg(RoboCatMocapCheetahBody2xFullextendEnvCfg):
    """Rigid-trunk foot-pattern-only mocap running ablation on the 2x-body robot, 6-8 m/s.

    Matched to ``RoboCatMocapFootBody2xFullextendEnvCfg``: same cheetah foot-pattern and
    position-based flight rewards, with the four waist joints fixed in the URDF. The
    waist-pitch reference and waist-deviation terms are removed because the rigid body has
    no waist joints, so the two arms differ only by the waist degrees of freedom.
    """

    speed_band = (6.0, 8.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG_BODY2X_FULLEXTEND
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        # The flexible mocap base class puts the waist in the action space; the rigid
        # body has no waist joints, so restrict the action to the twelve leg joints.
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        self.actions.joint_pos.scale = 0.25
        self.rewards.mocap_waist_pitch_track = None
        self.rewards.waist_deviation_l1 = None


@configclass
class RoboCatRigidMocapFootBody2xFullextendStage0EnvCfg(RoboCatRigidMocapFootBody2xFullextendEnvCfg):
    """Rigid-trunk foot-pattern-only mocap at 0-4 m/s: break out of the standing optimum."""

    speed_band = (0.0, 4.0)


@configclass
class RoboCatRigidMocapBasePitchBody2xFullextendEnvCfg(RoboCatRigidMocapFootBody2xFullextendEnvCfg):
    """Rigid-trunk running with a whole-body pitch guide (base_pitch) at 8-11 m/s.

    Same rigid body and foot/flight rewards as the rigid foot arm, but the (unavailable)
    waist-pitch reference is replaced by a speed-gated whole-trunk pitch term. This gives the
    rigid robot an equivalent pitch bootstrap to the flexible mainline's waist-pitch guide.
    """

    speed_band = (8.0, 11.0)

    def __post_init__(self):
        super().__post_init__()
        self.mocap_reference_file = r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_ref_rigid.npz"
        self.rewards.mocap_base_pitch_track = RewTerm(func=mocap_base_pitch_track, weight=2.0)


@configclass
class RoboCatRigidMocapBasePitchBody2xFullextendStage0EnvCfg(RoboCatRigidMocapBasePitchBody2xFullextendEnvCfg):
    """Rigid base-pitch guide at 0-4 m/s: break out of the standing optimum first."""

    speed_band = (0.0, 4.0)


@configclass
class RoboCatRigidMocapBasePitchBody2xFullextendStage1EnvCfg(RoboCatRigidMocapBasePitchBody2xFullextendEnvCfg):
    """Rigid base-pitch guide at 6-8 m/s: bridge the walk-to-run transition."""

    speed_band = (6.0, 8.0)


@configclass
class RoboCatRigidMocapBasePitchBody2xFullextendStage69EnvCfg(RoboCatRigidMocapBasePitchBody2xFullextendEnvCfg):
    """Rigid base-pitch guide at 6-9 m/s: the flexible mainline's stage-1 band."""

    speed_band = (6.0, 9.0)


@configclass
class RoboCatRigidMocapBasePitchOriginalEnvCfg(RoboCatMocapCheetahSpineEnvCfg):
    """Rigid-trunk original-morphology running with a whole-body pitch guide at 4-6 m/s.

    Matched to ``RoboCatMocapCheetahSpineEnvCfg``: same cheetah spine reference and
    position-based flight reward, but on the stock-length rigid trunk with the stock leg
    actuators. The unavailable waist-pitch reference is replaced by a speed-gated
    whole-trunk pitch term, so the two arms differ only by the waist degrees of freedom.
    """

    speed_band = (4.0, 6.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = RIGID_ROBOCAT_CFG
        self.mocap_reference_file = r"D:\IsaacLabRL\workspace\robocat\mocap\cheetah_ref_rigid.npz"
        self.commands.base_velocity.ranges.lin_vel_x = self.speed_band
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        self.actions.joint_pos.scale = 0.25
        self.rewards.mocap_waist_pitch_track = None
        self.rewards.waist_deviation_l1 = None
        self.rewards.mocap_base_pitch_track = RewTerm(func=mocap_base_pitch_track, weight=2.0)


@configclass
class RoboCatRigidMocapFootBody2xFullextendHighEnvCfg(RoboCatRigidMocapFootBody2xFullextendEnvCfg):
    """Rigid-trunk foot-pattern-only mocap running at the headline 8-11 m/s band.

    Matched to ``RoboCatMocapFootBody2xFullextendHighEnvCfg``: identical foot-pattern and
    flight rewards, with the four waist joints fixed in the URDF, so the two arms differ
    only by the waist degrees of freedom.
    """

    speed_band = (8.0, 11.0)


@configclass
class RoboCatRigidBoundEnvCfg(RoboCatRigidFastEnvCfg):
    """Rigid-trunk high-speed variant with the same bound gait reward as the flexible spine."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.bound_gait = RewTerm(
            func=bound_gait_reward,
            weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


@configclass
class RoboCatRigidBound34EnvCfg(RoboCatRigidBoundEnvCfg):
    """Rigid bound over the 3.0-4.0 m/s speed band."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (3.0, 4.0)


@configclass
class RoboCatRigidBound45EnvCfg(RoboCatRigidBoundEnvCfg):
    """Rigid bound over the 4.0-5.0 m/s speed band."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (4.0, 5.0)


@configclass
class RoboCatRigidBound56EnvCfg(RoboCatRigidBoundEnvCfg):
    """Rigid bound over the 5.0-6.0 m/s speed band."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (5.0, 6.0)


@configclass
class RoboCatRigidAirRightingEnvCfg(RoboCatRigidFlatEnvCfg):
    """Rigid-trunk air-righting control (legs only, no waist)."""

    tilt_range: tuple[float, float] = (3.14, 3.14)

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 1.5
        self.scene.robot.init_state.pos = (0.0, 0.0, 1.5)
        self.scene.robot.init_state.joint_pos = {
            ".*L_hip_joint": 0.0,
            ".*R_hip_joint": 0.0,
            ".*_thigh_joint": 0.5,
            ".*_calf_joint": -1.0,
        }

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

        self.observations.policy.velocity_commands = None

        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.feet_air_time = None
        self.rewards.lin_vel_z_l2 = None
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.dof_acc_l2 = None
        self.rewards.base_height_l2 = None
        self.rewards.flat_orientation_l2.weight = 0.0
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
        self.terminations.base_contact = None
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.5,
            ".*_thigh_joint": 1.0,
            ".*_calf_joint": 1.0,
        }


@configclass
class RoboCatRigidAirRightingS1EnvCfg(RoboCatRigidAirRightingEnvCfg):
    tilt_range = (0.52, 1.57)


@configclass
class RoboCatRigidAirRightingS2EnvCfg(RoboCatRigidAirRightingEnvCfg):
    tilt_range = (1.57, 2.79)


@configclass
class RoboCatRigidAirRightingS3EnvCfg(RoboCatRigidAirRightingEnvCfg):
    tilt_range = (3.14, 3.14)


@configclass
class RoboCatRigidAirRightingSO3EnvCfg(RoboCatRigidAirRightingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_with_random_orientation,
            mode="reset",
            params={"pose_range": {}, "velocity_range": {}},
        )
