"""Joint mapping between the policy (simulation joint names and order) and RQ1's servos.

Joint angles are in the simulation's convention: radians, 0 = the URDF zero pose. For each servo of a joint:
    joint angle = sign * (tick - zero_tick) * rad_per_tick / gear
A joint driven by two servos (the abductions) reads as the mean of the two and writes both.
``zero_tick`` and ``sign`` per servo come from ``calibration.yaml`` (written by ``calibrate.py``).
"""

from __future__ import annotations

import os

import numpy as np
import yaml

from dxl_bus import MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
LEG_NAMES = ("FL", "FR", "RL", "RR")
JOINT_NAMES = ["spine_front_joint", "spine_back_joint"] + [
    f"{leg}_{part}_joint" for leg in LEG_NAMES for part in ("abduction", "hip", "knee")
]


class _IgnorePythonTags(yaml.SafeLoader):
    """deploy.yaml is written by Isaac Lab with python/tuple and python/object tags; read them as plain data."""


def _construct_python(loader, tag_suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_IgnorePythonTags.add_multi_constructor("tag:yaml.org,2002:python/", _construct_python)


def load_yaml(path: str) -> dict:
    with open(path) as file:
        return yaml.load(file, Loader=_IgnorePythonTags) or {}


def load_hardware(path: str | None = None) -> dict:
    return load_yaml(path or os.path.join(HERE, "hardware.yaml"))


def load_calibration(path: str | None = None) -> dict | None:
    path = path or os.path.join(HERE, "calibration.yaml")
    return load_yaml(path) if os.path.exists(path) else None


def joint_kind(name: str) -> str:
    """spine, abduction, hip or knee."""
    return name.split("_")[0] if name.startswith("spine") else name.split("_")[1]


class JointMap:
    """Converts between servo ticks (bus order: ``ids``) and joint angles (``joint_names`` order)."""

    def __init__(self, joint_names: list[str], hardware: dict, calibration: dict | None):
        self.joint_names = list(joint_names)
        joints = hardware["joints"]
        missing = [name for name in self.joint_names if name not in joints]
        if missing:
            raise KeyError(f"hardware.yaml joints has no entry for {missing}")

        self.ids, self.models, self.servo_joint, self.gear = [], [], [], []
        for j, name in enumerate(self.joint_names):
            spec = joints[name]
            model = MODELS[spec["model"]]
            for servo_id in spec["ids"]:
                self.ids.append(int(servo_id))
                self.models.append(model)
                self.servo_joint.append(j)
                self.gear.append(float(spec.get("gear", 1.0)))
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("hardware.yaml: a servo ID is used twice")
        self.servo_joint = np.array(self.servo_joint)
        self.gear = np.array(self.gear, dtype=np.float32)
        self.rad_per_tick = np.array([m.rad_per_tick for m in self.models], dtype=np.float32)
        self.servo_count = np.bincount(self.servo_joint, minlength=len(self.joint_names)).astype(np.float32)

        limits = hardware["joint_limits"]
        self.lower = np.array([limits[joint_kind(n)][0] for n in self.joint_names], dtype=np.float32)
        self.upper = np.array([limits[joint_kind(n)][1] for n in self.joint_names], dtype=np.float32)

        key = [str(i) for i in self.ids]
        self.calibrated = calibration is not None and all(k in calibration for k in key)
        if self.calibrated:
            self.zero = np.array([calibration[k]["zero_tick"] for k in key], dtype=np.float32)
            self.sign = np.array([calibration[k]["sign"] for k in key], dtype=np.float32)
        else:
            self.zero = np.array([m.center_tick for m in self.models], dtype=np.float32)
            self.sign = np.ones(len(self.ids), dtype=np.float32)

    def _per_joint(self, per_servo: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.servo_joint, weights=per_servo, minlength=len(self.joint_names))
        return (sums / self.servo_count).astype(np.float32)

    def servo_angles(self, ticks) -> np.ndarray:
        """Joint angle implied by each servo (bus order)."""
        return self.sign * (np.asarray(ticks, dtype=np.float32) - self.zero) * self.rad_per_tick / self.gear

    def angles(self, ticks) -> np.ndarray:
        return self._per_joint(self.servo_angles(ticks))

    def velocities(self, servo_speeds) -> np.ndarray:
        return self._per_joint(self.sign * np.asarray(servo_speeds, dtype=np.float32) / self.gear)

    def ticks(self, angles) -> list[int]:
        angles = np.clip(np.asarray(angles, dtype=np.float32), self.lower, self.upper)[self.servo_joint]
        return [int(round(t)) for t in self.zero + self.sign * angles * self.gear / self.rad_per_tick]
