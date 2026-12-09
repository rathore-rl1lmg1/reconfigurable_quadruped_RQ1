# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy runner for :class:`RQ1PPO`.

HIMLoco's ``HIMOnPolicyRunner`` with the algorithm swapped: the rollout loop, logging, and checkpoint
save/load are inherited, so checkpoints have the same format and load in HIMLoco's ``play.py`` and ONNX
export.
"""

from __future__ import annotations

from himloco_lab.rsl_rl import HIMOnPolicyRunner
from himloco_lab.rsl_rl.modules import HIMActorCritic

from .algorithm import RQ1PPO


class RQ1PPORunner(HIMOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
        # Not calling HIMOnPolicyRunner.__init__: it would build a HIMPPO and its rollout buffer first.
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        if env.num_privileged_obs is None:
            raise ValueError("RQ1PPO needs a 'critic' observation group (HIMLoco's estimator reads it).")
        self.num_actor_obs = env.num_obs
        self.num_critic_obs = env.num_privileged_obs

        actor_critic = HIMActorCritic(
            env.num_obs, env.num_privileged_obs, env.num_one_step_obs, env.num_actions, **self.policy_cfg
        ).to(device)
        self.alg = RQ1PPO(actor_critic, device=device, **self.alg_cfg)

        self.num_steps_per_env = train_cfg["num_steps_per_env"]
        self.save_interval = train_cfg["save_interval"]
        self.alg.init_storage(
            env.num_envs, self.num_steps_per_env, [env.num_obs], [env.num_privileged_obs], [env.num_actions]
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.logger_type = self.cfg["logger"].lower()

    def log(self, locs, width=80, pad=35):
        super().log(locs, width, pad)
        stats = getattr(self.alg, "last_stats", None)
        if stats and self.writer is not None:
            self.writer.add_scalar("Policy/kl", stats["kl"], locs["it"])
            self.writer.add_scalar("Policy/entropy", stats["entropy"], locs["it"])
            self.writer.add_scalar("Policy/clip_fraction", stats["clip_frac"], locs["it"])
