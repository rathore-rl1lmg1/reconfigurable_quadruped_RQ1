# Running a trained policy on the real RQ1

This folder runs on the robot's onboard computer. It needs no Isaac Lab, GPU or PyTorch: the policy runs with
`onnxruntime`, the servos through the Dynamixel SDK (Protocol 1.0).

| File | What it does |
|---|---|
| `hardware.yaml` | Serial port, the servo model, IDs and gear ratio of every joint, joint limits, servo settings, IMU. **Edit this.** |
| `calibrate.py` | Checks the servos and IMU, and records each servo's direction and zero into `calibration.yaml`. |
| `deploy.py` | The 50 Hz control loop: sensors → observation → policy → servo targets, with keyboard control. |
| `dxl_bus.py` | Mixed AX-12A / MX-28 / MX-64 / MX-106 bus: reads every servo, writes all goals in one sync write. |
| `imu.py` | IMU → body-frame gyro and projected gravity (BNO055 included; add your own IMU here). |
| `robot.py` | Joint ↔ servo mapping: gear ratios, the two AX-12As of each abduction joint, calibration. |

## Actuators

| Joints | Servo | Gear | Joint torque / speed |
|---|---|---|---|
| spine front, spine back | MX-64 | direct | 6.0 N·m, 63 rpm |
| abduction (×4) | 2 × AX-12A | 1.5 : 1 | 4.5 N·m, 39 rpm |
| hip (×4) | MX-106 | direct | 8.4 N·m, 45 rpm |
| knee (×4) | MX-28 | 1.6 : 1 belt | 4.0 N·m, 34 rpm |

18 servos for 14 joints. A joint angle is `sign × (tick − zero_tick) × rad_per_tick / gear` for each of its
servos (AX-12A: 1024 ticks over 300°; MX: 4096 ticks over 360°).

## 1. Install (on the robot)

```bash
pip install numpy pyyaml onnxruntime dynamixel-sdk pyserial
pip install adafruit-circuitpython-bno055      # only for the BNO055 IMU
sudo usermod -aG dialout $USER                 # serial access; log out and in again
```

All servos must run **Protocol 1.0** firmware at the same baud rate (1 Mbps by default).

## 2. Describe your robot in `hardware.yaml`

- `port`: the U2D2 / USB adapter, e.g. `/dev/ttyUSB0`.
- `joints`: the servo IDs of each joint. **The defaults (1-18) are placeholders.** List both AX-12A IDs of
  every abduction joint.
- `imu`: `type: bno055` (or `none` for bench tests only) and `rotation` from the IMU's axes to the robot's
  (x forward, y left, z up).

```bash
python calibrate.py ping
```

## 3. Calibrate (torque stays off; you move the joints by hand)

Support the body so the legs hang freely.

```bash
python calibrate.py directions   # for each joint, move it the way the prompt says
python calibrate.py zero         # put the robot in its standing pose, press Enter
python calibrate.py read         # check: standing pose reads spine 0, abduction 0, hip +0.30, knee -0.60
python calibrate.py imu          # check: level = (0, 0, -1), front down -> x > 0, right down -> y < 0
```

Directions are the simulation's (from the URDF, the same on all four legs):

| Joint | Positive direction |
|---|---|
| spine front | front section nose **up** |
| spine back | back section tail **down** |
| abduction | foot moves to the robot's **left** |
| hip | foot swings **forward** |
| knee | foot swings **forward** (lower leg) |

`zero` records the standing pose (spine and abduction 0, hip 0.3 rad, knee −0.6 rad: feet under the hips) by
default; `--pose urdf_zero` records the CAD zero pose instead, if you have a jig for it. For the abduction
joints, `read` also shows each of the two servos: they must agree, or they will fight each other.

## 4. Get the policy from training

`play.py` exports the policy; copy two files from the run folder to the robot:

```
logs/himloco_rsl_rl/rq1_flat/<run>/exported/rq1_policy.onnx
logs/himloco_rsl_rl/rq1_flat/<run>/params/deploy.yaml
```

## 5. Run

```bash
# a) no hardware at all: checks the files and the loop on any computer
python deploy.py --policy rq1_policy.onnx --deploy_cfg deploy.yaml --fake

# b) dry run on the robot: reads servos and IMU, runs the policy, prints the targets; nothing moves
python deploy.py --policy rq1_policy.onnx --deploy_cfg deploy.yaml

# c) torque on: robot on a stand first, then on the ground
python deploy.py --policy rq1_policy.onnx --deploy_cfg deploy.yaml --execute
```

| Key | Action |
|---|---|
| `p` | start walking |
| `space` | stop: back to the standing pose |
| `w` / `s` | forward / backward speed ±0.05 m/s |
| `a` / `d` | left / right speed ±0.05 m/s |
| `q` / `e` | turn left / right ±0.2 rad/s |
| `z` | zero the command |
| `x` | quit: return to standing, torque off (`--keep_torque` to keep it on) |

The status line shows the loop time; **it must stay under 20 ms** (training ran at 50 Hz). Reading 18 servos
one by one is the slow part: set each servo's Return Delay Time to 0.

## Safety

- First runs on a stand with the feet off the ground, and a hand on the power switch.
- Every target is clamped to `joint_limits` and may change by at most `max_target_step` (0.15 rad) per step.
- Lower `torque_limit` in `hardware.yaml` for the first tests.
- Never walk with `imu: type: none`.

## Sim-to-real notes

- The servos' own position controllers (MX PID, AX compliance) are not the simulated PD (Kp 20-30). Tune
  `mx.p_gain` and `ax12.compliance_slope`.
- The simulation models the belt and gears as ideal; backlash in the abduction gears and knee belts is not
  simulated.
