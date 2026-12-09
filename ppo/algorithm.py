# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with HIMLoco's history estimator, for RQ1.

The policy is HIMLoco's ``HIMActorCritic``: an estimator reads the stacked observation history and predicts
base linear velocity and a 16-d latent; the actor sees [current step, velocity, latent]; the critic sees the
privileged observations. Each PPO mini-batch also trains the estimator (velocity regression + a contrastive
"swap" loss), as in HIMLoco's ``HIMPPO``.

Differences from ``HIMPPO``:

* ``update`` returns the mean estimation and swap losses over all mini-batches (``HIMPPO`` returns only the
  last mini-batch's), and also the mean KL, entropy and clip fraction.
* The estimator learning rate can be decoupled from the adaptive PPO learning rate
  (``estimator_learning_rate``; ``None`` keeps HIMLoco's behaviour of following it).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from himloco_lab.rsl_rl.modules import HIMActorCritic

from .storage import RolloutStorage, Transition


class RQ1PPO:
    """Clipped PPO with an adaptive (KL-based) learning rate."""

    actor_critic: HIMActorCritic

    def __init__(
        self,
        actor_critic: HIMActorCritic,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1.0e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float | None = 0.01,
        estimator_learning_rate: float | None = None,
        device: str = "cpu",
        **kwargs,
    ):
        if kwargs:
            print(f"[RQ1PPO] ignoring unknown arguments: {sorted(kwargs)}")
        if schedule not in ("adaptive", "fixed"):
            raise ValueError(f"schedule must be 'adaptive' or 'fixed', got {schedule!r}")

        self.device = device
        self.actor_critic = actor_critic.to(device)
        # The estimator has its own optimizer (inside HIMEstimator); this one covers its parameters too, but
        # they receive no gradient from the PPO loss because the actor reads the estimator under no_grad.
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.storage: RolloutStorage | None = None
        self.transition = Transition()

        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.clip_param = clip_param
        self.gamma = gamma
        self.lam = lam
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.schedule = schedule
        self.desired_kl = desired_kl
        self.estimator_learning_rate = estimator_learning_rate

    # ---- rollout ----

    def init_storage(self, num_envs, num_steps, actor_obs_shape, critic_obs_shape, action_shape):
        """Same signature as ``HIMPPO.init_storage`` (shapes are one-element lists)."""
        self.storage = RolloutStorage(
            num_envs, num_steps, actor_obs_shape[0], critic_obs_shape[0], action_shape[0], self.device
        )

    def train_mode(self):
        self.actor_critic.train()

    def test_mode(self):
        self.actor_critic.eval()

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        t = self.transition
        t.actions = self.actor_critic.act(obs).detach()
        t.values = self.actor_critic.evaluate(critic_obs).detach()
        t.actions_log_prob = self.actor_critic.get_actions_log_prob(t.actions).detach()
        t.action_mean = self.actor_critic.action_mean.detach()
        t.action_sigma = self.actor_critic.action_std.detach()
        t.observations = obs
        t.critic_observations = critic_obs
        return t.actions

    def process_env_step(self, rewards, dones, infos, next_critic_obs):
        t = self.transition
        t.next_critic_observations = next_critic_obs.clone()
        t.rewards = rewards.clone()
        t.dones = dones
        # Episodes cut by the time limit did not fail: bootstrap them with the value of the last state.
        if "time_outs" in infos:
            t.rewards += self.gamma * torch.squeeze(t.values * infos["time_outs"].unsqueeze(1).to(self.device), 1)
        self.storage.add(t)
        self.transition = Transition()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    # ---- learning ----

    def _adapt_learning_rate(self, mu, sigma, old_mu, old_sigma) -> torch.Tensor:
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma / old_sigma + 1.0e-5)
                + (torch.square(old_sigma) + torch.square(old_mu - mu)) / (2.0 * torch.square(sigma))
                - 0.5,
                dim=-1,
            ).mean()
        if self.schedule == "adaptive" and self.desired_kl is not None:
            if kl > self.desired_kl * 2.0:
                self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
            elif 0.0 < kl < self.desired_kl / 2.0:
                self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
        return kl

    def update(self) -> tuple[float, float, float, float]:
        """One PPO update over the stored rollout.

        Returns mean (value loss, surrogate loss, estimation loss, swap loss), the order HIMLoco's runner
        logs them in. KL, entropy and clip fraction are kept in :attr:`last_stats`.
        """
        totals = dict(value=0.0, surrogate=0.0, estimation=0.0, swap=0.0, kl=0.0, entropy=0.0, clip_frac=0.0)
        num_updates = 0

        for b in self.storage.mini_batches(self.num_mini_batches, self.num_learning_epochs):
            self.actor_critic.act(b.observations)
            log_prob = self.actor_critic.get_actions_log_prob(b.actions)
            values = self.actor_critic.evaluate(b.critic_observations)
            mu, sigma = self.actor_critic.action_mean, self.actor_critic.action_std
            entropy = self.actor_critic.entropy.mean()

            kl = self._adapt_learning_rate(mu, sigma, b.old_mu, b.old_sigma)

            # Estimator: predicts next-step base velocity from the history (own optimizer).
            est_lr = self.learning_rate if self.estimator_learning_rate is None else self.estimator_learning_rate
            estimation_loss, swap_loss = self.actor_critic.estimator.update(
                b.observations, b.next_critic_observations, lr=est_lr
            )

            # Clipped surrogate.
            advantages = torch.squeeze(b.advantages)
            ratio = torch.exp(log_prob - torch.squeeze(b.old_actions_log_prob))
            surrogate = -advantages * ratio
            surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value loss, optionally clipped around the rollout's values.
            if self.use_clipped_value_loss:
                values_clipped = b.old_values + (values - b.old_values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.max(
                    (values - b.returns).pow(2), (values_clipped - b.returns).pow(2)
                ).mean()
            else:
                value_loss = (b.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            totals["value"] += value_loss.item()
            totals["surrogate"] += surrogate_loss.item()
            totals["estimation"] += estimation_loss
            totals["swap"] += swap_loss
            totals["kl"] += kl.item()
            totals["entropy"] += entropy.item()
            totals["clip_frac"] += ((ratio - 1.0).abs() > self.clip_param).float().mean().item()
            num_updates += 1

        self.storage.clear()
        means = {k: v / max(num_updates, 1) for k, v in totals.items()}
        self.last_stats = means
        return means["value"], means["surrogate"], means["estimation"], means["swap"]
