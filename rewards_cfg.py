"""Reward terms for the RQ1 HIMLoco velocity tasks.

To tune: change the numbers in the TWEAK HERE block below; the class under it only wires them up.
Weight sign: + is a reward, - is a penalty, 0 switches a term off.

Keep the name ``track_lin_vel_xy``: HIMLoco's speed curriculum (``lin_vel_cmd_levels``) reads that term.
"""

from himloco_lab.tasks.locomotion import mdp

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import rq1_mdp
from .rq1_cfg import FOOT_BODY_NAMES, JOINT_NAMES, NOMINAL_BASE_HEIGHT, SPINE_JOINT_NAMES

# =====================================================================================================
# TWEAK HERE
# =====================================================================================================

# ---- weights ----
W = dict(
    # task: follow the velocity command
    track_lin_vel_xy=1.0,
    track_ang_vel_z=0.5,
    # base motion
    base_linear_velocity=-2.0,  # vertical bouncing (z speed^2)
    base_angular_velocity=-0.05,  # roll/pitch rates^2
    flat_orientation_l2=-0.5,  # body tilt
    base_height_l2=-3.0,  # (height - BASE_HEIGHT_TARGET)^2
    # joints and actuation
    joint_acc=-2.5e-7,
    energy=-2.0e-5,  # sum |torque * joint speed|
    action_rate=-0.01,  # change of action between steps
    smoothness=-0.01,  # second difference of actions
    spine_deviation=-0.1,  # spine away from straight (|angle|); lower it to let the spine help more
    # feet
    feet_height_body=-0.01,  # swing feet away from SWING_FOOT_HEIGHT_B
    feet_gait=0.2,  # +1 per foot matching the trot pattern (max 4)
    feet_air_time=0.5,  # per landing: (air time - FEET_AIR_TIME_MIN); rewards real steps
    feet_stuck=-1.0,  # seconds a foot stays down or up past FEET_MAX_PHASE_TIME
    feet_slide=-0.1,  # speed of planted feet
    # contacts and limits
    undesired_contacts=-1.0,  # abduction/hip/knee touching the ground
    joint_pos_limits=-2.0,  # beyond 90 % of the URDF limits
    stand_still=-0.1,  # leave the default pose while the command is ~0
)

# ---- velocity tracking: reward = exp(-error^2 / std^2) ----
# Smaller std = stricter. Keep it small next to the commands (<= 0.6 m/s): a std as wide as the commands lets
# the robot earn most of the reward by standing still.
LIN_VEL_TRACKING_STD = 0.25  # m/s
ANG_VEL_TRACKING_STD = 0.5  # rad/s

# ---- body ----
BASE_HEIGHT_TARGET = NOMINAL_BASE_HEIGHT  # m above the terrain (0.35 m in the default stance)

# ---- gait: trot, diagonal pairs FL+RR then FR+RL. Order: FL FR RL RR ----
GAIT_PERIOD = 0.5  # s per full cycle
GAIT_STANCE_FRACTION = 0.5  # part of the cycle each foot is on the ground
TROT_PHASE_OFFSETS = [0.0, 0.5, 0.5, 0.0]

# ---- feet ----
SWING_FOOT_CLEARANCE = 0.06  # m above standing height for swing feet
FEET_AIR_TIME_MIN = 0.15  # s, steps shorter than this are penalized by feet_air_time (swing is ~0.25 s)
FEET_MAX_PHASE_TIME = 0.5  # s, longest a foot may stay planted or lifted while walking

# ---- contacts ----
UNDESIRED_CONTACT_BODIES = [".*_abduction", ".*_hip", ".*_knee"]
UNDESIRED_CONTACT_FORCE = 1.0  # N

# ---- standing ----
STAND_STILL_COMMAND = 0.1  # command norm below which stand_still applies

# =====================================================================================================
# Wiring (no tuning below)
# =====================================================================================================

CMD = "base_velocity"
ALL_JOINTS = SceneEntityCfg("robot", joint_names=list(JOINT_NAMES))
SPINE = SceneEntityCfg("robot", joint_names=list(SPINE_JOINT_NAMES))
FEET = SceneEntityCfg("robot", body_names=list(FOOT_BODY_NAMES), preserve_order=True)
FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=list(FOOT_BODY_NAMES), preserve_order=True)
# Standing feet are ~0.341 m below the base (foot-sphere centre), so the swing target in the body frame is:
SWING_FOOT_HEIGHT_B = -(0.341 - SWING_FOOT_CLEARANCE)


@configclass
class RQ1RewardsCfg:
    """RQ1 velocity-tracking rewards. Weights and parameters come from the TWEAK HERE block."""

    # ---- task ----
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=W["track_lin_vel_xy"],
        params={"command_name": CMD, "std": LIN_VEL_TRACKING_STD},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=W["track_ang_vel_z"],
        params={"command_name": CMD, "std": ANG_VEL_TRACKING_STD},
    )

    # ---- base motion ----
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=W["base_linear_velocity"])
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=W["base_angular_velocity"])
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=W["flat_orientation_l2"])
    base_height_l2 = RewTerm(
        func=mdp.base_height,
        weight=W["base_height_l2"],
        params={"target_height": BASE_HEIGHT_TARGET, "sensor_cfg": SceneEntityCfg("base_height_scanner")},
    )

    # ---- joints and actuation ----
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=W["joint_acc"], params={"asset_cfg": ALL_JOINTS})
    energy = RewTerm(func=mdp.energy, weight=W["energy"], params={"asset_cfg": ALL_JOINTS})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=W["action_rate"])
    smoothness = RewTerm(func=mdp.smoothness, weight=W["smoothness"])
    spine_deviation = RewTerm(func=mdp.joint_deviation_l1, weight=W["spine_deviation"], params={"asset_cfg": SPINE})

    # ---- feet ----
    feet_height_body = RewTerm(
        func=mdp.feet_height_body,
        weight=W["feet_height_body"],
        params={"asset_cfg": FEET, "target_height": SWING_FOOT_HEIGHT_B, "command_name": CMD},
    )
    feet_gait = RewTerm(
        func=mdp.feet_gait,
        weight=W["feet_gait"],
        params={
            "period": GAIT_PERIOD,
            "offset": TROT_PHASE_OFFSETS,
            "threshold": GAIT_STANCE_FRACTION,
            "sensor_cfg": FEET_CONTACT,
            "command_name": CMD,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=W["feet_air_time"],
        params={"sensor_cfg": FEET_CONTACT, "command_name": CMD, "threshold": FEET_AIR_TIME_MIN},
    )
    feet_stuck = RewTerm(
        func=rq1_mdp.feet_stuck,
        weight=W["feet_stuck"],
        params={
            "sensor_cfg": FEET_CONTACT,
            "command_name": CMD,
            "max_time": FEET_MAX_PHASE_TIME,
            "command_threshold": STAND_STILL_COMMAND,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide, weight=W["feet_slide"], params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET}
    )

    # ---- contacts and limits ----
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=W["undesired_contacts"],
        params={
            "threshold": UNDESIRED_CONTACT_FORCE,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_BODIES),
        },
    )
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=W["joint_pos_limits"], params={"asset_cfg": ALL_JOINTS})
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=W["stand_still"],
        params={"command_name": CMD, "command_threshold": STAND_STILL_COMMAND, "asset_cfg": ALL_JOINTS},
    )
