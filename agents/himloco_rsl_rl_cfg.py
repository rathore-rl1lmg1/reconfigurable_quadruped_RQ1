# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HIMLoco runner settings for RQ1 (same as HIMLoco's Go2 ``PPORunnerCfg``)."""

from himloco_lab.rsl_rl.config import HIMOnPolicyRunnerCfg, HIMPPOActorCriticCfg, HIMPPPOAlgorithmCfg

from isaaclab.utils import configclass


@configclass
class RQ1RoughHIMRunnerCfg(HIMOnPolicyRunnerCfg):
    num_steps_per_env = 100
    max_iterations = 15000
    save_interval = 100
    experiment_name = "rq1_rough"
    # Actor/estimator input: current step + 5 past steps of the "policy" group (6 x 51 = 306 values).
    history_length = 5
    policy = HIMPPOActorCriticCfg(
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        init_noise_std=1.0,
        activation="elu",
        normalize_obs=False,
    )
    algorithm = HIMPPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class RQ1FlatHIMRunnerCfg(RQ1RoughHIMRunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "rq1_flat"
