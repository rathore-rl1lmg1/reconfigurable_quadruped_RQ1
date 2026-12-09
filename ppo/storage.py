# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rollout buffer for the RQ1 PPO, with GAE returns."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch


@dataclass
class Transition:
    """One environment step for every robot, as recorded by :meth:`RQ1PPO.act`/``process_env_step``."""

    observations: torch.Tensor | None = None  # actor input: stacked history
    critic_observations: torch.Tensor | None = None
    next_critic_observations: torch.Tensor | None = None  # the estimator's targets
    actions: torch.Tensor | None = None
    rewards: torch.Tensor | None = None
    dones: torch.Tensor | None = None
    values: torch.Tensor | None = None
    actions_log_prob: torch.Tensor | None = None
    action_mean: torch.Tensor | None = None
    action_sigma: torch.Tensor | None = None


@dataclass
class MiniBatch:
    observations: torch.Tensor
    critic_observations: torch.Tensor
    next_critic_observations: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_actions_log_prob: torch.Tensor
    old_mu: torch.Tensor
    old_sigma: torch.Tensor


class RolloutStorage:
    """Fixed-size buffer of ``num_steps`` x ``num_envs`` transitions."""

    def __init__(self, num_envs: int, num_steps: int, obs_dim: int, critic_obs_dim: int, action_dim: int, device):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = device

        def buf(*dims, dtype=torch.float32):
            return torch.zeros(num_steps, num_envs, *dims, dtype=dtype, device=device)

        self.observations = buf(obs_dim)
        self.critic_observations = buf(critic_obs_dim)
        self.next_critic_observations = buf(critic_obs_dim)
        self.actions = buf(action_dim)
        self.rewards = buf(1)
        self.dones = buf(1, dtype=torch.bool)
        self.values = buf(1)
        self.actions_log_prob = buf(1)
        self.mu = buf(action_dim)
        self.sigma = buf(action_dim)
        self.returns = buf(1)
        self.advantages = buf(1)
        self.step = 0

    def add(self, t: Transition) -> None:
        if self.step >= self.num_steps:
            raise RuntimeError("Rollout buffer overflow: call clear() after each update.")
        i = self.step
        self.observations[i].copy_(t.observations)
        self.critic_observations[i].copy_(t.critic_observations)
        self.next_critic_observations[i].copy_(t.next_critic_observations)
        self.actions[i].copy_(t.actions)
        self.rewards[i].copy_(t.rewards.view(-1, 1))
        self.dones[i].copy_(t.dones.view(-1, 1).bool())
        self.values[i].copy_(t.values)
        self.actions_log_prob[i].copy_(t.actions_log_prob.view(-1, 1))
        self.mu[i].copy_(t.action_mean)
        self.sigma[i].copy_(t.action_sigma)
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """Generalized advantage estimation, then advantages normalized over the whole rollout."""
        advantage = torch.zeros_like(last_values)
        for i in reversed(range(self.num_steps)):
            next_values = last_values if i == self.num_steps - 1 else self.values[i + 1]
            not_done = 1.0 - self.dones[i].float()
            delta = self.rewards[i] + not_done * gamma * next_values - self.values[i]
            advantage = delta + not_done * gamma * lam * advantage
            self.returns[i] = advantage + self.values[i]
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def mini_batches(self, num_mini_batches: int, num_epochs: int) -> Iterator[MiniBatch]:
        """Shuffled mini-batches; the same shuffle is reused every epoch."""
        batch_size = self.num_envs * self.num_steps
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, device=self.device)

        flat = {
            name: getattr(self, name).flatten(0, 1)
            for name in (
                "observations", "critic_observations", "next_critic_observations", "actions", "values",
                "advantages", "returns", "actions_log_prob", "mu", "sigma",
            )
        }  # fmt: skip
        for _ in range(num_epochs):
            for k in range(num_mini_batches):
                idx = indices[k * mini_batch_size : (k + 1) * mini_batch_size]
                yield MiniBatch(
                    observations=flat["observations"][idx],
                    critic_observations=flat["critic_observations"][idx],
                    next_critic_observations=flat["next_critic_observations"][idx],
                    actions=flat["actions"][idx],
                    old_values=flat["values"][idx],
                    advantages=flat["advantages"][idx],
                    returns=flat["returns"][idx],
                    old_actions_log_prob=flat["actions_log_prob"][idx],
                    old_mu=flat["mu"][idx],
                    old_sigma=flat["sigma"][idx],
                )
