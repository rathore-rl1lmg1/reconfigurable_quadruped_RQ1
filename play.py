# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained RQ1 policy (from ``train.py`` here or HIMLoco's ``train.py``) and export it.

    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/rq1/play.py \
        --task Isaac-Velocity-Flat-RQ1-Play-v0

* Loads the latest checkpoint of the task's experiment (``logs/himloco_rsl_rl/rq1_{flat,rough}``), or
  ``--load_run`` / ``--checkpoint``. A training task name is switched to its ``-Play`` version.
* Exports the policy next to the checkpoint, in ``exported/``: ``policy.pt`` (TorchScript, estimator +
  actor), ``rq1_policy.onnx`` (the same in one ONNX file, for ``deploy/deploy.py``) and ``encoder.onnx`` +
  ``policy.onnx``. Skip with ``--no_export``.
* ``--lin_vel_x/--lin_vel_y/--ang_vel_z`` set one fixed command for every robot (default: the Play task's
  0.2 m/s straight ahead). The speed curriculum is off, so the command stays as given.
* Prints robot 0's commanded and measured velocity every ``--print_every`` seconds (0: never).
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# This file sits inside the task package; keep its folder off sys.path.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

parser = argparse.ArgumentParser(description="Play a trained RQ1 policy.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-RQ1-Play-v0", help="Task name.")
parser.add_argument("--agent", type=str, default="rq1_ppo_cfg", help="Agent config entry point.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of robots (Play tasks: 64).")
parser.add_argument("--seed", type=int, default=None, help="Seed.")
parser.add_argument("--experiment_name", type=str, default=None, help="Folder under logs/himloco_rsl_rl.")
parser.add_argument("--load_run", type=str, default=None, help="Run folder (regex); default: the latest.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file (regex) or full path.")
parser.add_argument("--lin_vel_x", type=float, default=None, help="Forward command, m/s.")
parser.add_argument("--lin_vel_y", type=float, default=None, help="Sideways command, m/s (left +).")
parser.add_argument("--ang_vel_z", type=float, default=None, help="Turning command, rad/s (left +).")
parser.add_argument(
    "--random_speed",
    type=float,
    default=None,
    help="Each robot walks a random direction: vx, vy in [-S, S] m/s (turning off), new command every few seconds.",
)
parser.add_argument("--no_export", action="store_true", default=False, help="Do not export TorchScript/ONNX.")
parser.add_argument("--print_every", type=float, default=2.0, help="Velocity printout period in seconds.")
parser.add_argument("--real-time", action="store_true", default=False, help="Slow down to real time.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video, then quit.")
parser.add_argument("--video_length", type=int, default=500, help="Video length in steps (50 steps = 1 s).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
if "-Play" not in args_cli.task:
    args_cli.task = args_cli.task.replace("-v0", "-Play-v0")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below needs the simulator."""

import gymnasium as gym
import time

import torch
from himloco_lab.rsl_rl import HimlocoVecEnvWrapper
from himloco_lab.utils import export_himloco_policy_as_onnx

import isaaclab_tasks  # noqa: F401  (registers the RQ1 tasks)
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.manager_based.locomotion.rq1.agents.rq1_ppo_cfg import (
    RQ1RoughPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.rq1.ppo.export import (
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_tasks.manager_based.locomotion.rq1.ppo.runner import RQ1PPORunner
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


def _checkpoint_path(agent_cfg) -> str:
    if args_cli.checkpoint and os.path.isfile(os.path.expanduser(args_cli.checkpoint)):
        return retrieve_file_path(os.path.expanduser(args_cli.checkpoint))
    log_root = os.path.abspath(os.path.join("logs", "himloco_rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Looking for checkpoints in {log_root}")
    return get_checkpoint_path(
        log_root, args_cli.load_run or agent_cfg.load_run, args_cli.checkpoint or agent_cfg.load_checkpoint
    )


def _set_command(env_cfg) -> None:
    """Fixed command for every robot, and no speed curriculum to change it."""
    cmd = env_cfg.commands.base_velocity
    env_cfg.curriculum.lin_vel_cmd_levels = None
    if args_cli.random_speed is not None:
        s = abs(args_cli.random_speed)
        cmd.heading_command = False
        cmd.ranges.lin_vel_x = (-s, s)
        cmd.ranges.lin_vel_y = (-s, s)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.low_vel_env_lin_x_ranges = (-s, s)
        cmd.rel_standing_envs = 0.0
        return
    if args_cli.lin_vel_x is None and args_cli.lin_vel_y is None and args_cli.ang_vel_z is None:
        return
    vx = args_cli.lin_vel_x if args_cli.lin_vel_x is not None else 0.0
    vy = args_cli.lin_vel_y if args_cli.lin_vel_y is not None else 0.0
    wz = args_cli.ang_vel_z if args_cli.ang_vel_z is not None else 0.0
    cmd.heading_command = False
    cmd.ranges.lin_vel_x = (vx, vx)
    cmd.ranges.lin_vel_y = (vy, vy)
    cmd.ranges.ang_vel_z = (wz, wz)
    cmd.low_vel_env_lin_x_ranges = (vx, vx)
    cmd.rel_standing_envs = 0.0


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RQ1RoughPPORunnerCfg):
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    agent_cfg.device = env_cfg.sim.device
    _set_command(env_cfg)

    resume_path = _checkpoint_path(agent_cfg)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
        print(f"[INFO] Recording {args_cli.video_length} steps to {os.path.join(log_dir, 'videos', 'play')}")
    env = HimlocoVecEnvWrapper(
        env, history_length=agent_cfg.history_length, privileged_history_length=agent_cfg.privileged_history_length
    )

    print(f"[INFO] Loading {resume_path}")
    # Short rollout buffer: play never updates the policy.
    agent_cfg.num_steps_per_env = 1
    runner = RQ1PPORunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)

    if not args_cli.no_export:
        export_dir = os.path.join(log_dir, "exported")
        # Not HIMLoco's JIT export: it assumes the Go2's 45-value step (see ppo/export.py).
        export_policy_as_jit(runner.alg.actor_critic, export_dir, "policy.pt")
        # One-file ONNX (estimator + actor) for the robot: deploy/deploy.py loads this.
        export_policy_as_onnx(runner.alg.actor_critic, export_dir, "rq1_policy.onnx")
        export_himloco_policy_as_onnx(
            runner.alg.actor_critic,
            path=export_dir,
            encoder_filename="encoder.onnx",
            policy_filename="policy.onnx",
            verbose=False,
        )
        print(f"[INFO] Exported policy.pt, rq1_policy.onnx, encoder.onnx and policy.onnx to {export_dir}")

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    dt = base_env.step_dt
    print_steps = int(round(args_cli.print_every / dt)) if args_cli.print_every > 0 else 0

    obs = env.get_observations()
    step = 0
    while simulation_app.is_running():
        start = time.time()
        with torch.inference_mode():
            obs, *_ = env.step(policy(obs))
        step += 1

        if print_steps and step % print_steps == 0:
            c = base_env.command_manager.get_command("base_velocity")[0]
            v = robot.data.root_lin_vel_b[0]
            w = robot.data.root_ang_vel_b[0, 2]
            h = robot.data.root_pos_w[0, 2] - base_env.scene.env_origins[0, 2]
            print(
                f"[t={step * dt:6.1f}s] robot 0  cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}"
                f"  |  actual vx {v[0]:+.2f} vy {v[1]:+.2f} wz {w:+.2f}  |  base {h:.3f} m above origin"
            )

        if args_cli.video and step >= args_cli.video_length:
            break
        if args_cli.real_time:
            time.sleep(max(0.0, dt - (time.time() - start)))

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
