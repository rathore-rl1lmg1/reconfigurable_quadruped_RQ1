# RQ1 — Reconfigurable Quadruped (Isaac Lab task package)

Velocity-tracking locomotion for RQ1: a Dynamixel quadruped with 3-DoF legs (abduction, hip, knee) and a
2-DoF pitching spine (14 joints, 18 servos). Trained with HIMLoco PPO in Isaac Lab, deployed with ONNX.

<p align="center"><img src="media/rq1_cad.png" width="60%" alt="RQ1 CAD model"><br><sub>RQ1 CAD model in its standing pose: front body (red), centre body (grey-blue) and back body (green), joined by the two spine joints; abduction servos in blue, legs in gold.</sub></p>

## Tasks

| Task id | Terrain |
|---|---|
| `Isaac-Velocity-Flat-RQ1-v0` / `-Play-v0` | flat plane |
| `Isaac-Velocity-Rough-RQ1-v0` / `-Play-v0` | cobblestone rough terrain |

## Files

| File | Contents |
|---|---|
| `rq1_cfg.py` | Articulation: URDF, joint names, default stance, DC-motor actuator models per servo type. |
| `rq1_scene_cfg.py` | Flat and rough scenes, contact sensors. |
| `rough_env_cfg.py`, `flat_env_cfg.py` | Commands, observations (6-step history), actions, events, terminations. |
| `rewards_cfg.py` | All reward weights and constants in one **TWEAK HERE** block (trot gait, spine deviation, …). |
| `rq1_mdp.py` | Custom terms (`feet_stuck`). |
| `agents/` | HIMLoco runner configs (`rq1_flat`, `rq1_rough`). |
| `ppo/` | PPO + HIM estimator, runner, TorchScript / ONNX export (`rq1_policy.onnx`). |
| `train.py`, `play.py`, `spawn.py` | Train, play/export, and inspect the robot in the scene. |
| `assets/urdf/` | Sim URDF (with measured masses) and the original CAD export, with meshes. Override with `RQ1_URDF_PATH`. |
| `media/` | Images. |
| `deploy/` | Running the policy on the real robot — see [deploy/README.md](deploy/README.md). |

## Install

Requires Isaac Lab and [himloco_lab](https://github.com/OpenRobotLab/HIMLoco). Copy this folder to
`source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/rq1/`; the tasks register on import.

## Usage

```bash
# look at the robot
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/rq1/spawn.py --terrain flat

# train
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/rq1/train.py \
  --task Isaac-Velocity-Flat-RQ1-v0 --num_envs 4096 --headless

# play the latest checkpoint (also exports rq1_policy.onnx for deploy/)
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/rq1/play.py \
  --task Isaac-Velocity-Flat-RQ1-Play-v0 --num_envs 16
```
