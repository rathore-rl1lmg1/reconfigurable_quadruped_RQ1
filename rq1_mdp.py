"""RQ1-specific MDP terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_stuck(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    max_time: float = 0.5,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize feet that stay planted or stay in the air longer than ``max_time`` while walking.

    Every foot has to keep stepping (no dragging a leg, no holding a leg up). Returns the sum over feet of the
    seconds past ``max_time``.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    air = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    over = torch.clamp(air - max_time, min=0.0) + torch.clamp(contact - max_time, min=0.0)
    moving = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return torch.sum(over, dim=1) * moving
