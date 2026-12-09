"""RQ1 reconfigurable quadruped: robot config, scenes, flat/rough HIMLoco velocity tasks, PPO, train/play and
hardware deployment. See README.md."""

import gymnasium as gym

from . import agents

_ENTRY = "himloco_lab.envs:HimlocoManagerBasedRLEnv"

for _terrain in ("Flat", "Rough"):
    for _suffix, _cfg in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"Isaac-Velocity-{_terrain}-RQ1{_suffix}-v0",
            entry_point=_ENTRY,
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.{_terrain.lower()}_env_cfg:RQ1{_terrain}EnvCfg{_cfg}",
                "himloco_rsl_rl_cfg": f"{agents.__name__}.himloco_rsl_rl_cfg:RQ1{_terrain}HIMRunnerCfg",
                "rq1_ppo_cfg": f"{agents.__name__}.rq1_ppo_cfg:RQ1{_terrain}PPORunnerCfg",
            },
        )
