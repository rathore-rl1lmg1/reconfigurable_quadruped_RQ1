"""HIMLoco velocity task for RQ1 on flat ground.

Same MDP as ``RQ1RoughEnvCfg``. The ground is a generated flat mesh (not an infinite plane) so the height
scanners still work and the observation sizes match the rough task: a flat policy can be fine-tuned on rough.
"""

import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass

from .rough_env_cfg import RQ1RoughEnvCfg, RQ1RoughEnvCfg_PLAY

FLAT_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=10.0,
    num_rows=5,
    num_cols=5,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
)


def _make_flat(cfg: RQ1RoughEnvCfg) -> None:
    cfg.scene.terrain.terrain_generator = FLAT_TERRAIN_CFG.copy()
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum.terrain_levels = None


@configclass
class RQ1FlatEnvCfg(RQ1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _make_flat(self)


@configclass
class RQ1FlatEnvCfg_PLAY(RQ1RoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _make_flat(self)
        self.scene.terrain.terrain_generator.num_cols = 5
