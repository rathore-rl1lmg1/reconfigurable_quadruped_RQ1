"""Run a trained RQ1 policy on the real robot (Dynamixel AX/MX servos + IMU). No Isaac Lab needed.

Copy two files from a training run to the robot:
    <run>/exported/rq1_policy.onnx       (written by play.py)
    <run>/params/deploy.yaml             (written by train.py)

    python deploy.py --policy rq1_policy.onnx --deploy_cfg deploy.yaml             # dry run: read only
    python deploy.py --policy rq1_policy.onnx --deploy_cfg deploy.yaml --execute   # torque on
    python deploy.py --policy rq1_policy.onnx --deploy_cfg deploy.yaml --fake      # no hardware (PC test)

Keys (terminal):  p start walking   SPACE stop (stand)   w/s forward/back   a/d left/right
                  q/e turn left/right   z zero command   x quit

Each 20 ms step (50 Hz, as in training) builds the same 51-value observation as the simulation:
    command (3) | gyro x 0.25 (3) | projected gravity (3) | joint pos - default (14) | joint vel x 0.05 (14) |
    last action (14)
stacks the last 6 steps (newest first), runs the policy, and sends default + 0.25 x action to the servos.
"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
import tty

import numpy as np

from dxl_bus import DxlBus, FakeBus
from imu import LevelImu, make_imu
from robot import JointMap, load_calibration, load_hardware, load_yaml

OBS_TERMS = ("velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action")
CMD_STEP = {"w": (0, 0.05), "s": (0, -0.05), "a": (1, 0.05), "d": (1, -0.05), "q": (2, 0.2), "e": (2, -0.2)}


class Policy:
    """rq1_policy.onnx (onnxruntime) or policy.pt (TorchScript): obs history -> 18 actions."""

    def __init__(self, path: str):
        if path.endswith(".onnx"):
            import onnxruntime as ort

            self._session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self._input = self._session.get_inputs()[0].name
            self.num_obs = int(self._session.get_inputs()[0].shape[1])
            self._run = lambda x: self._session.run(None, {self._input: x})[0]
        else:
            import torch

            module = torch.jit.load(path, map_location="cpu").eval()
            self.num_obs = None

            def run(x):
                with torch.inference_mode():
                    return module(torch.from_numpy(x)).numpy()

            self._run = run

    def __call__(self, obs_history: np.ndarray) -> np.ndarray:
        return self._run(obs_history[None].astype(np.float32))[0]


class Keys:
    """Non-blocking single-key input from the terminal (does nothing if stdin is not a terminal)."""

    def __init__(self):
        self.enabled = sys.stdin.isatty()
        if self.enabled:
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())

    def get(self) -> str | None:
        if self.enabled and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
        return None

    def close(self) -> None:
        if self.enabled:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)


class Controller:
    def __init__(self, args, hardware: dict, deploy_cfg: dict):
        action_cfg = deploy_cfg["actions"]["JointPositionAction"]
        self.joint_names = list(action_cfg["joint_names"])
        self.action_scale = np.asarray(action_cfg["scale"], dtype=np.float32)
        # With use_default_offset, the action offset is the default (standing) joint position.
        self.default = np.asarray(action_cfg["offset"], dtype=np.float32)
        self.action_clip = np.asarray(action_cfg["clip"], dtype=np.float32) if action_cfg.get("clip") else None
        obs_cfg = deploy_cfg["observations"]
        missing = [t for t in OBS_TERMS if t not in obs_cfg]
        if missing or list(obs_cfg)[: len(OBS_TERMS)] != list(OBS_TERMS):
            raise ValueError(f"deploy.yaml observations must be {OBS_TERMS} in this order; got {list(obs_cfg)}")
        self.obs_scale = {t: np.asarray(obs_cfg[t]["scale"], dtype=np.float32) for t in OBS_TERMS}
        self.obs_clip = {t: obs_cfg[t].get("clip") for t in OBS_TERMS}
        self.history_length = int(deploy_cfg.get("history_length", 6))
        self.dt = float(deploy_cfg.get("step_dt", 0.02))
        ranges = deploy_cfg["commands"]["base_velocity"]["ranges"]
        self.cmd_low = np.array([ranges["lin_vel_x"][0], ranges["lin_vel_y"][0], ranges["ang_vel_z"][0]], np.float32)
        self.cmd_high = np.array([ranges["lin_vel_x"][1], ranges["lin_vel_y"][1], ranges["ang_vel_z"][1]], np.float32)

        self.policy = Policy(args.policy)
        self.step_size = 3 + 3 + 3 + 3 * len(self.joint_names)
        if self.policy.num_obs is not None and self.policy.num_obs != self.step_size * self.history_length:
            raise ValueError(
                f"Policy expects {self.policy.num_obs} inputs, deploy.yaml gives {self.history_length} x {self.step_size}"
            )

        calibration = load_calibration(args.calibration)
        self.map = JointMap(self.joint_names, hardware, calibration)
        if not self.map.calibrated and not args.fake:
            raise SystemExit("No calibration.yaml for these servos: run 'python calibrate.py directions' and 'zero'.")
        self.hardware = hardware
        self.execute = args.execute or args.fake
        if args.fake:
            self.bus = FakeBus(self.map.ids, self.map.models, start_ticks=self.map.ticks(self.default), dt=self.dt)
            self.imu = LevelImu()
        else:
            self.bus = DxlBus(hardware["port"], int(hardware["baudrate"]), self.map.ids, self.map.models)
            missing_ids = self.bus.missing_ids()
            if missing_ids:
                self.bus.close()
                raise SystemExit(f"Servos not answering: {missing_ids}")
            self.imu = make_imu(hardware["imu"])
        self.velocity_from_diff = hardware.get("velocity_source", "servo") == "diff"
        self.max_step = float(hardware.get("max_target_step", 0.2))

        self.command = np.clip(np.array([args.vx, args.vy, args.wz], np.float32), self.cmd_low, self.cmd_high)
        self.last_action = np.zeros(len(self.joint_names), np.float32)
        self.history = None
        self.prev_q = None
        self.target = None

    # ---- hardware ----
    def read_state(self):
        ticks, speeds = self.bus.read()
        q = self.map.angles(ticks)
        if self.velocity_from_diff:
            dq = np.zeros_like(q) if self.prev_q is None else (q - self.prev_q) / self.dt
        else:
            dq = self.map.velocities(speeds)
        self.prev_q = q
        gyro, gravity = self.imu.read()
        return q, dq, gyro, gravity

    def send(self, target: np.ndarray) -> None:
        if self.target is not None:
            target = self.target + np.clip(target - self.target, -self.max_step, self.max_step)
        self.target = np.clip(target, self.map.lower, self.map.upper)
        if self.execute:
            self.bus.write_goal_ticks(self.map.ticks(self.target))

    def power_on(self) -> None:
        if not self.execute:
            return
        hw = self.hardware
        self.bus.configure(int(hw["torque_limit"]), hw["ax12"], hw["mx"])
        self.bus.set_speed(int(hw["stand_speed"]))
        q = self.map.angles(self.bus.read()[0])
        self.target = q
        self.bus.write_goal_ticks(self.map.ticks(q))  # hold where it is: no jump when torque comes on
        self.bus.set_torque(True)

    def move_to(self, pose: np.ndarray, seconds: float) -> None:
        """Interpolate the joint targets to ``pose`` (standing up / stopping)."""
        start = self.target.copy() if self.target is not None else self.map.angles(self.bus.read()[0])
        steps = max(1, int(seconds / self.dt))
        for i in range(1, steps + 1):
            self.send(start + (i / steps) * (pose - start))
            time.sleep(self.dt)

    # ---- policy ----
    def observation(self, q, dq, gyro, gravity) -> np.ndarray:
        values = {
            "velocity_commands": self.command,
            "base_ang_vel": gyro,
            "projected_gravity": gravity,
            "joint_pos_rel": q - self.default,
            "joint_vel_rel": dq,
            "last_action": self.last_action,
        }
        parts = []
        for term in OBS_TERMS:
            value = np.asarray(values[term], np.float32) * self.obs_scale[term]
            if self.obs_clip[term]:
                value = np.clip(value, *self.obs_clip[term])
            parts.append(value)
        return np.concatenate(parts).astype(np.float32)

    def policy_step(self, q, dq, gyro, gravity) -> None:
        if self.history is None:  # first step: no previous action, history filled with this step
            self.last_action[:] = 0.0
            self.history = np.tile(self.observation(q, dq, gyro, gravity), self.history_length)
        else:  # newest step first, as in training
            obs = self.observation(q, dq, gyro, gravity)
            self.history = np.concatenate((obs, self.history[: -self.step_size]))
        action = self.policy(self.history)
        if self.action_clip is not None:
            action = np.clip(action, self.action_clip[:, 0], self.action_clip[:, 1])
        self.last_action = action.astype(np.float32)
        self.send(self.default + self.action_scale * self.last_action)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, help="rq1_policy.onnx or policy.pt")
    parser.add_argument("--deploy_cfg", required=True, help="deploy.yaml of the same training run")
    parser.add_argument("--hardware", default=None, help="hardware.yaml (default: next to this script)")
    parser.add_argument("--calibration", default=None, help="calibration.yaml (default: next to this script)")
    parser.add_argument("--execute", action="store_true", help="Turn torque on and move the robot.")
    parser.add_argument("--fake", action="store_true", help="No hardware: fake servos and a level IMU.")
    parser.add_argument("--vx", type=float, default=0.0, help="Start command, forward m/s.")
    parser.add_argument("--vy", type=float, default=0.0, help="Start command, left m/s.")
    parser.add_argument("--wz", type=float, default=0.0, help="Start command, turn rad/s (left +).")
    parser.add_argument("--autostart", action="store_true", help="Start walking right after standing up.")
    parser.add_argument("--duration", type=float, default=None, help="Quit after this many seconds of walking.")
    parser.add_argument("--keep_torque", action="store_true", help="Leave torque on when quitting.")
    args = parser.parse_args()

    hardware = load_hardware(args.hardware)
    controller = Controller(args, hardware, load_yaml(args.deploy_cfg))
    mode = "FAKE HARDWARE" if args.fake else ("TORQUE ON" if args.execute else "DRY RUN (read only, nothing moves)")
    print(f"[{mode}] policy {os.path.basename(args.policy)}, {len(controller.joint_names)} joints, "
          f"{1.0 / controller.dt:.0f} Hz, history {controller.history_length}")
    print(__doc__.split("Keys (terminal):")[1].split("Each 20 ms")[0].strip())

    keys = Keys()
    walking = args.autostart
    loop_times = []
    walk_start = time.perf_counter()
    last_print = time.perf_counter()
    try:
        controller.power_on()
        if controller.execute:
            print("Standing up ...")
            controller.move_to(controller.default, 3.0)
            controller.bus.set_speed(int(hardware["policy_speed"]))
        walk_start = time.perf_counter()
        next_tick = time.perf_counter()
        while True:
            key = keys.get()
            if key == "x":
                break
            if key == "p" and not walking:
                walking, controller.history = True, None
                walk_start = time.perf_counter()
                print("\nWalking.")
            elif key == " " and walking:
                walking = False
                print("\nStopping.")
                controller.bus.set_speed(int(hardware["stand_speed"])) if controller.execute else None
                controller.move_to(controller.default, 1.0)
                controller.bus.set_speed(int(hardware["policy_speed"])) if controller.execute else None
            elif key in CMD_STEP:
                axis, step = CMD_STEP[key]
                controller.command[axis] = np.clip(
                    controller.command[axis] + step, controller.cmd_low[axis], controller.cmd_high[axis]
                )
            elif key == "z":
                controller.command[:] = 0.0

            t0 = time.perf_counter()
            q, dq, gyro, gravity = controller.read_state()
            if walking:
                controller.policy_step(q, dq, gyro, gravity)
            elif controller.execute:
                controller.send(controller.default)
            loop_times.append(time.perf_counter() - t0)

            now = time.perf_counter()
            if now - last_print > 1.0:
                c = controller.command
                worst = max(loop_times) * 1000
                print(
                    f"\r{'WALK ' if walking else 'STAND'} cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f} | "
                    f"loop {np.mean(loop_times) * 1000:.1f} ms (max {worst:.1f}{' OVER 20 ms' if worst > 20 else ''})"
                    f" | gravity {np.round(gravity, 2)}   ",
                    end="",
                    flush=True,
                )
                if not controller.execute and walking:
                    print(f"\n  targets (rad): {np.round(controller.target, 2)}")
                loop_times.clear()
                last_print = now
            if walking and args.duration is not None and now - walk_start > args.duration:
                break
            next_tick += controller.dt
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        keys.close()
        print()
        if controller.execute:
            print("Returning to the standing pose ...")
            try:
                controller.bus.set_speed(int(hardware["stand_speed"]))
                controller.move_to(controller.default, 1.5)
                if not args.keep_torque:
                    controller.bus.set_torque(False)
                    print("Torque off.")
            except Exception as exc:  # keep shutting down even if the bus fails
                print(f"Shutdown error: {exc}")
        controller.bus.close()


if __name__ == "__main__":
    main()
