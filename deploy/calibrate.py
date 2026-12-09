"""RQ1 hardware checks and calibration. Torque stays OFF in every mode: move the joints by hand.

    python calibrate.py ping                  # every servo in hardware.yaml answers?
    python calibrate.py directions            # find each servo's direction (do this first)
    python calibrate.py zero                  # record a known pose (default: the standing pose)
    python calibrate.py zero --pose urdf_zero # ... or the CAD/URDF zero pose
    python calibrate.py read                  # live joint angles with the current calibration
    python calibrate.py imu                   # live projected gravity and gyro, to check the IMU mounting

Simulation joint directions (from the URDF; the same on all four legs), used by ``directions``:
    spine_front +  front section nose UP          spine_back +  back section tail DOWN
    abduction  +   foot moves to the robot's LEFT
    hip        +   foot swings FORWARD             knee +  foot swings FORWARD (lower leg)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import yaml

from dxl_bus import DxlBus
from imu import make_imu
from robot import HERE, JOINT_NAMES, JointMap, joint_kind, load_calibration, load_hardware

POSITIVE_MOTION = {
    "spine_front_joint": "tip the FRONT section nose UP",
    "spine_back_joint": "tip the BACK section tail DOWN",
    "abduction": "move the foot to the robot's LEFT",
    "hip": "swing the foot FORWARD",
    "knee": "swing the foot FORWARD (bend the lower leg forward)",
}
# Poses for 'zero' (rad, simulation convention).
POSES = {
    "stance": {"spine": 0.0, "abduction": 0.0, "hip": 0.3, "knee": -0.6},
    "urdf_zero": {"spine": 0.0, "abduction": 0.0, "hip": 0.0, "knee": 0.0},
}
POSE_TEXT = {
    "stance": "the STANDING POSE: spine straight, legs straight down sideways (abduction 0), hips 0.3 rad (17 deg)\n"
    "  forward, knees 0.6 rad (34 deg) back, so each foot is under its hip",
    "urdf_zero": "the CAD/URDF ZERO POSE: every joint at the angle it has in the CAD assembly",
}
CALIBRATION_FILE = os.path.join(HERE, "calibration.yaml")


def open_bus(hardware: dict, joint_map: JointMap) -> DxlBus:
    bus = DxlBus(hardware["port"], int(hardware["baudrate"]), joint_map.ids, joint_map.models)
    bus.set_torque(False)
    return bus


def save_calibration(data: dict) -> None:
    with open(CALIBRATION_FILE, "w") as file:
        file.write("# Written by calibrate.py, keyed by servo ID.\n")
        file.write("# joint angle = sign * (tick - zero_tick) * rad_per_tick / gear\n")
        yaml.safe_dump(data, file, sort_keys=False)
    print(f"Saved {CALIBRATION_FILE}")


def cmd_ping(hardware: dict, args) -> None:
    joint_map = JointMap(JOINT_NAMES, hardware, None)
    bus = open_bus(hardware, joint_map)
    missing = bus.missing_ids()
    bus.close()
    if missing:
        sys.exit(f"NO ANSWER from servo IDs {missing}")
    print(f"All {len(joint_map.ids)} servos answer.")


def cmd_directions(hardware: dict, args) -> None:
    joint_map = JointMap(JOINT_NAMES, hardware, None)
    calibration = load_calibration() or {}
    bus = open_bus(hardware, joint_map)
    for j, name in enumerate(JOINT_NAMES):
        servos = [i for i in range(len(joint_map.ids)) if joint_map.servo_joint[i] == j]
        motion = POSITIVE_MOTION.get(name, POSITIVE_MOTION.get(joint_kind(name)))
        input(f"\n{name}: hold the joint still, then press Enter ...")
        start = np.array(bus.read()[0])
        print(f"  Now slowly {motion} by about 20 degrees and hold it.")
        deadline = time.time() + 15.0
        while time.time() < deadline:
            delta = np.array(bus.read()[0]) - start
            # ~10 degrees at the servo, for every servo of this joint
            if all(abs(delta[i]) > 0.17 / joint_map.rad_per_tick[i] for i in servos):
                break
            time.sleep(0.05)
        else:
            print("  Not enough movement in 15 s; skipped.")
            continue
        for i in servos:
            sign = 1 if delta[i] > 0 else -1
            entry = calibration.setdefault(str(joint_map.ids[i]), {"zero_tick": joint_map.models[i].center_tick})
            entry["sign"] = sign
            entry["joint"] = name
            print(f"  servo {joint_map.ids[i]}: ticks {int(start[i])} -> {int(start[i] + delta[i])}: sign {sign:+d}")
    bus.close()
    save_calibration(calibration)


def cmd_zero(hardware: dict, args) -> None:
    calibration = load_calibration()
    joint_map = JointMap(JOINT_NAMES, hardware, None)
    if calibration is None or not all(str(i) in calibration and "sign" in calibration[str(i)] for i in joint_map.ids):
        sys.exit("Run 'calibrate.py directions' first.")
    bus = open_bus(hardware, joint_map)
    print(f"\nPut the robot in {POSE_TEXT[args.pose]}.\nSupport the body so the legs are free.\n")
    input("Press Enter to record ...")
    ticks = bus.read()[0]
    bus.close()
    pose = POSES[args.pose]
    for i, servo_id in enumerate(joint_map.ids):
        name = JOINT_NAMES[joint_map.servo_joint[i]]
        angle = pose[joint_kind(name)]
        entry = calibration[str(servo_id)]
        # tick = zero + sign * angle * gear / rad_per_tick  ->  zero = tick - sign * angle * gear / rad_per_tick
        entry["zero_tick"] = round(ticks[i] - entry["sign"] * angle * joint_map.gear[i] / joint_map.rad_per_tick[i], 1)
        print(f"  {name:20s} servo {servo_id:3d}: tick {ticks[i]} -> zero tick {entry['zero_tick']}")
    save_calibration(calibration)


def cmd_read(hardware: dict, args) -> None:
    joint_map = JointMap(JOINT_NAMES, hardware, load_calibration())
    if not joint_map.calibrated:
        print("(not calibrated: angles assume the centre tick = 0 and positive = increasing ticks)")
    bus = open_bus(hardware, joint_map)
    try:
        while True:
            ticks = bus.read()[0]
            angles = joint_map.angles(ticks)
            servo_angles = joint_map.servo_angles(ticks)
            lines = []
            for j, name in enumerate(JOINT_NAMES):
                per_servo = [f"{servo_angles[i]:+.2f}" for i in range(len(ticks)) if joint_map.servo_joint[i] == j]
                extra = f"   (servos {' '.join(per_servo)})" if len(per_servo) > 1 else ""
                lines.append(f"{name:20s} {angles[j]:+.2f}{extra}")
            print("\033[H\033[J" + "joint angles (rad), Ctrl+C to quit\n" + "\n".join(lines), flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


def cmd_imu(hardware: dict, args) -> None:
    imu = make_imu(hardware["imu"])
    print(
        "Expected: level -> gravity (0, 0, -1); front tipped down -> x > 0; right side tipped down -> y < 0;\n"
        "turning left (counter-clockwise from above) -> gyro z > 0. If not, fix imu.rotation in hardware.yaml."
    )
    try:
        while True:
            gyro, gravity = imu.read()
            print(f"\rgravity {np.round(gravity, 2)}   gyro {np.round(gyro, 2)} rad/s     ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("ping", "directions", "zero", "read", "imu"))
    parser.add_argument("--pose", choices=tuple(POSES), default="stance", help="Pose for 'zero'.")
    parser.add_argument("--hardware", default=None, help="hardware.yaml (default: next to this script)")
    args = parser.parse_args()
    hardware = load_hardware(args.hardware)
    {"ping": cmd_ping, "directions": cmd_directions, "zero": cmd_zero, "read": cmd_read, "imu": cmd_imu}[args.mode](
        hardware, args
    )


if __name__ == "__main__":
    main()
