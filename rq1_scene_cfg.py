"""Flat-ground and rough-terrain scenes for RQ1.

``RQ1FlatSceneCfg``  - infinite flat plane.
``RQ1RoughSceneCfg`` - HIMLoco's Go2 terrain (``COBBLESTONE_ROAD_CFG``: slopes, noisy slopes, stairs, obstacles).
RQ1 stands 0.35 m tall, a little taller than the Go2, so the terrain is used unscaled.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from himloco_lab.tasks.locomotion.robots.go2.velocity_env_cfg import COBBLESTONE_ROAD_CFG

from .rq1_cfg import RQ1_CFG

_GROUND_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    friction_combine_mode="multiply",
    restitution_combine_mode="multiply",
    static_friction=1.0,
    dynamic_friction=1.0,
)


@configclass
class RQ1FlatSceneCfg(InteractiveSceneCfg):
    """RQ1 robot(s) on an infinite flat plane."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=_GROUND_MATERIAL,
        debug_vis=False,
    )

    robot: ArticulationCfg = RQ1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


@configclass
class RQ1RoughSceneCfg(RQ1FlatSceneCfg):
    """RQ1 robot(s) on HIMLoco's Go2 terrain."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=_GROUND_MATERIAL,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.5)),
        debug_vis=False,
    )
