# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train an RQ1 velocity task with RQ1's own PPO (``ppo/``).

    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/rq1/train.py \
        --task Isaac-Velocity-Flat-RQ1-v0 --headless

Same flow as HIMLoco's ``scripts/himloco_rsl_rl/train.py``; only the runner differs. Checkpoints go to
``logs/himloco_rsl_rl/<experiment_name>/<date>_<run_name>/`` and play with HIMLoco's ``play.py``.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# This file sits inside the task package; keep its folder off sys.path so "agents", "ppo", ... are only
# importable through the package.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

parser = argparse.ArgumentParser(description="Train an RQ1 velocity task with the RQ1 PPO.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-RQ1-v0", help="Task name.")
parser.add_argument("--agent", type=str, default="rq1_ppo_cfg", help="Agent config entry point.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of robots.")
parser.add_argument("--seed", type=int, default=None, help="Seed (-1: random).")
parser.add_argument("--max_iterations", type=int, default=None, help="PPO iterations.")
parser.add_argument("--experiment_name", type=str, default=None, help="Log folder under logs/himloco_rsl_rl.")
parser.add_argument("--run_name", type=str, default=None, help="Suffix of the run folder.")
parser.add_argument("--logger", type=str, default=None, choices={"tensorboard", "wandb", "neptune"})
parser.add_argument("--log_project_name", type=str, default=None, help="wandb/neptune project.")
parser.add_argument("--resume", action="store_true", default=False, help="Resume from a checkpoint.")
parser.add_argument("--load_run", type=str, default=None, help="Run folder (regex) to resume from.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file (regex) to resume from.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args  # the rest goes to Hydra

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below needs the simulator."""

import gymnasium as gym
import inspect
import random
import shutil
from datetime import datetime

import torch
from himloco_lab.rsl_rl import HimlocoVecEnvWrapper
from himloco_lab.utils import export_deploy_cfg

import isaaclab_tasks  # noqa: F401  (registers the RQ1 tasks)
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.manager_based.locomotion.rq1.agents.rq1_ppo_cfg import (
    RQ1RoughPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.rq1.ppo.runner import RQ1PPORunner
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _apply_cli(agent_cfg: RQ1RoughPPORunnerCfg) -> None:
    if args_cli.seed is not None:
        agent_cfg.seed = random.randint(0, 10000) if args_cli.seed == -1 else args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    for name in ("experiment_name", "run_name", "logger", "load_run"):
        if getattr(args_cli, name) is not None:
            setattr(agent_cfg, name, getattr(args_cli, name))
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    agent_cfg.resume = args_cli.resume or agent_cfg.resume
    if args_cli.log_project_name is not None and agent_cfg.logger in {"wandb", "neptune"}:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.neptune_project = args_cli.log_project_name


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RQ1RoughPPORunnerCfg):
    _apply_cli(agent_cfg)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    agent_cfg.device = env_cfg.sim.device

    log_root = os.path.abspath(os.path.join("logs", "himloco_rsl_rl", agent_cfg.experiment_name))
    run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.join(log_root, run)
    print(f"[INFO] Logging to {log_dir}")
    env_cfg.log_dir = log_dir
    # Resolve before this run's folder exists, so "latest run" means the previous one.
    resume_path = (
        get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint) if agent_cfg.resume else None
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = HimlocoVecEnvWrapper(
        env, history_length=agent_cfg.history_length, privileged_history_length=agent_cfg.privileged_history_length
    )
    print(
        f"[INFO] {env.num_envs} robots | one step: {env.num_one_step_obs} obs | actor input: {env.num_obs} "
        f"| critic input: {env.num_privileged_obs} | actions: {env.num_actions}"
    )

    runner = RQ1PPORunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if resume_path:
        print(f"[INFO] Resuming from {resume_path}")
        runner.load(resume_path)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    export_deploy_cfg(env.unwrapped, log_dir, history_length=agent_cfg.history_length, use_encoder=True)
    env_file = inspect.getfile(env_cfg.__class__)
    shutil.copy(env_file, os.path.join(log_dir, "params", os.path.basename(env_file)))

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
