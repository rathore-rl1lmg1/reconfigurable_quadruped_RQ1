"""Articulation configuration for RQ1, the reconfigurable quadruped (14 joints: 2-DoF spine + 4 x 3-DoF legs).

Body: three sections in a row (front, centre, back). The two spine joints pitch the front and back sections
against the centre section, which carries the root link ``base``. Each leg: ``*_abduction_joint`` (sideways),
``*_hip_joint`` and ``*_knee_joint`` (both pitch). Legs are ``FL, FR, RL, RR``.

The URDF (``assets/urdf/reconfigurable_quadruped.urdf``) is the CAD export (``complete_assembly_original.urdf``)
with a ``base`` root link in x-forward / y-left / z-up, mesh-based masses and inertias (5.05 kg in total), and a
``*_foot`` sphere at the tip of each knee, kept as its own body (``dont_collapse``).

Joint directions (from the URDF; the same on all four legs), used by ``deploy/calibrate.py``:
    abduction +  foot moves LEFT          hip +  foot swings FORWARD        knee +  foot swings FORWARD and up
    spine_front +  front section nose UP   spine_back +  back section tail DOWN
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

LEG_NAMES = ("FL", "FR", "RL", "RR")
SPINE_JOINT_NAMES = ("spine_front_joint", "spine_back_joint")
LEG_JOINT_NAMES = tuple(f"{leg}_{part}_joint" for leg in LEG_NAMES for part in ("abduction", "hip", "knee"))
JOINT_NAMES = SPINE_JOINT_NAMES + LEG_JOINT_NAMES

BASE_BODY_NAME = "base"
BODY_SECTION_NAMES = ("base", "body_front", "body_back")
FOOT_BODY_NAMES = tuple(f"{leg}_foot" for leg in LEG_NAMES)

# Joint order on the real robot (servo bus order) for HIMLoco's deploy-config export.
JOINT_SDK_NAMES = list(JOINT_NAMES)

DEFAULT_URDF_PATH = os.environ.get(
    "RQ1_URDF_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "urdf", "reconfigurable_quadruped.urdf"),
)

# Default stance: feet under the hips (the CAD zero pose puts each foot ~0.11 m in front of its knee).
DEFAULT_JOINT_POS = {"spine_.*_joint": 0.0, ".*_abduction_joint": 0.0, ".*_hip_joint": 0.3, ".*_knee_joint": -0.6}
# Base height above the ground in that stance (URDF kinematics: feet 0.341 m below the base + 12 mm foot radius).
NOMINAL_BASE_HEIGHT = 0.35
_SPAWN_HEIGHT = NOMINAL_BASE_HEIGHT + 0.02

# Reflected rotor inertia of the geared Dynamixel servos. Without it the light knees make the PD unstable at 5 ms.
ARMATURE = 0.01


@configclass
class RQ1ArticulationCfg(ArticulationCfg):
    """``ArticulationCfg`` plus the hardware joint order that HIMLoco's deploy export reads."""

    joint_sdk_names: list[str] = None


RQ1_CFG = RQ1ArticulationCfg(
    joint_sdk_names=JOINT_SDK_NAMES,
    spawn=sim_utils.UrdfFileCfg(
        asset_path=DEFAULT_URDF_PATH,
        fix_base=False,
        merge_fixed_joints=True,
        activate_contact_sensors=True,
        replace_cylinders_with_capsules=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # The collision hulls of neighbouring CAD parts overlap at the joints.
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, _SPAWN_HEIGHT),
        joint_pos=DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # Effort / velocity limits: Dynamixel stall torque and no-load speed at 12 V, times the gear ratio.
    actuators={
        # MX-64, direct drive: 6.0 N*m, 63 rpm
        "spine": DCMotorCfg(
            joint_names_expr=["spine_.*_joint"],
            effort_limit=6.0,
            saturation_effort=6.0,
            velocity_limit=6.597,
            stiffness=30.0,
            damping=0.8,
            friction=0.01,
            armature=ARMATURE,
        ),
        # 2 x AX-12A + 1.5:1 gear: 4.5 N*m, 39.3 rpm
        "abduction": DCMotorCfg(
            joint_names_expr=[".*_abduction_joint"],
            effort_limit=4.5,
            saturation_effort=4.5,
            velocity_limit=4.119,
            stiffness=20.0,
            damping=0.5,
            friction=0.01,
            armature=ARMATURE,
        ),
        # MX-106, direct drive: 8.4 N*m, 45 rpm
        "hip": DCMotorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=8.4,
            saturation_effort=8.4,
            velocity_limit=4.712,
            stiffness=30.0,
            damping=0.8,
            friction=0.01,
            armature=ARMATURE,
        ),
        # MX-28 + 1.6:1 belt: 4.0 N*m, 34.4 rpm
        "knee": DCMotorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit=4.0,
            saturation_effort=4.0,
            velocity_limit=3.6,
            stiffness=30.0,
            damping=0.8,
            friction=0.01,
            armature=ARMATURE,
        ),
    },
)
"""RQ1 spawned from its URDF, standing with the feet under the hips."""
