"""HIMLoco velocity task for RQ1 on rough terrain (HIMLoco's Go2 terrain).

Subclasses HIMLoco's Go2 ``RobotEnvCfg`` (himloco_lab, ``tasks/locomotion/robots/go2/velocity_env_cfg.py``):

* actor ("policy" group): proprioception only - command, base angular velocity, projected gravity, joint
  positions and velocities, last action (3 + 3 + 3 + 14 + 14 + 14 = 51 values). The runner stacks 6 steps.
* critic ("critic" group): the same, then true base linear velocity, the external force on the base and a
  height scan. HIMLoco's estimator reads the linear velocity right after the policy values: keep the order.
* rewards: ``rewards_cfg.RQ1RewardsCfg`` (all weights at the top of rewards_cfg.py).
"""

from himloco_lab.tasks.locomotion import mdp
from himloco_lab.tasks.locomotion.robots.go2.velocity_env_cfg import RobotEnvCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .rewards_cfg import RQ1RewardsCfg
from .rq1_cfg import BASE_BODY_NAME, BODY_SECTION_NAMES, JOINT_NAMES, NOMINAL_BASE_HEIGHT, RQ1_CFG
from .rq1_scene_cfg import RQ1RoughSceneCfg

# Commands (m/s, rad/s). The speed curriculum widens lin_vel_x up to LIN_VEL_X_LIMIT.
LIN_VEL_X_START = (-0.4, 0.4)
LIN_VEL_X_LIMIT = (-0.6, 0.6)
LIN_VEL_Y = (-0.3, 0.3)
ANG_VEL_Z = (-1.0, 1.0)


@configclass
class RQ1RoughEnvCfg(RobotEnvCfg):
    """HIMLoco velocity tracking for RQ1 on rough terrain."""

    rewards: RQ1RewardsCfg = RQ1RewardsCfg()

    def __post_init__(self):
        # Scene changes go before the parent's __post_init__ (it sets sensor periods and terrain flags from them).
        self.scene.num_envs = 4096
        self.scene.env_spacing = 1.5
        self.scene.robot = RQ1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain = RQ1RoughSceneCfg().terrain
        self.scene.terrain.terrain_generator = self.scene.terrain.terrain_generator.copy()
        self.scene.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
        )

        super().__post_init__()

        # ---- commands ----
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = LIN_VEL_X_START
        cmd.ranges.lin_vel_y = LIN_VEL_Y
        cmd.ranges.ang_vel_z = ANG_VEL_Z
        cmd.curriculums_limit_ranges = LIN_VEL_X_LIMIT
        cmd.low_vel_env_lin_x_ranges = LIN_VEL_X_START
        cmd.min_command_norm = 0.1

        # ---- actions and observations: all 14 joints, spine first, then FL FR RL RR ----
        self.actions.JointPositionAction.joint_names = list(JOINT_NAMES)
        self.actions.JointPositionAction.preserve_order = True
        joints = SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos_rel.params = {"asset_cfg": joints}
            group.joint_vel_rel.params = {"asset_cfg": joints}
        self.observations.critic.base_external_force.params = {
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        }
        self.observations.critic.height_scanner.params = {
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "offset": NOMINAL_BASE_HEIGHT,
        }

        # ---- events: masses and forces scaled from the 15 kg Go2 to the 5 kg RQ1 ----
        base = SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        self.events.add_base_mass.params["asset_cfg"] = base
        self.events.add_base_mass.params["mass_distribution_params"] = (-0.5, 1.0)
        self.events.randomize_rigid_body_com.params["asset_cfg"] = base
        self.events.randomize_rigid_body_com.params["com_range"] = {
            "x": (-0.02, 0.02),
            "y": (-0.02, 0.02),
            "z": (-0.02, 0.02),
        }
        self.events.external_force.params["asset_cfg"] = base
        self.events.external_force.params["force_range"] = (-10.0, 10.0)
        self.events.push_robot.params["asset_cfg"] = base
        self.events.push_robot.params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
        # Spine and abduction default to 0, so the Go2's scale-based joint reset would leave them there.
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINT_NAMES)),
                "position_range": (-0.1, 0.1),
                "velocity_range": (0.0, 0.0),
            },
        )

        # ---- terminations: any of the three body sections touching the ground ----
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=list(BODY_SECTION_NAMES)
        )


@configclass
class RQ1RoughEnvCfg_PLAY(RQ1RoughEnvCfg):
    """64 robots walking straight ahead across every difficulty level."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 64
        self.scene.terrain.terrain_generator.num_cols = 10
        self.scene.terrain.max_init_terrain_level = 10
        self.scene.terrain.terrain_generator.curriculum = True
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 0.3), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        )
        self.commands.base_velocity.low_vel_env_lin_x_ranges = (0.3, 0.3)
        self.events.add_base_mass = None
        self.events.randomize_rigid_body_com = None
        self.events.push_robot = None
