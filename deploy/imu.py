"""IMU readers. Each returns body-frame angular velocity (rad/s) and projected gravity (unit vector).

Projected gravity is the direction of gravity seen from the body, as in simulation: (0, 0, -1) when the robot
is level, x > 0 when the front tips down, y < 0 when the right side tips down.

To use another IMU, add a class with ``read() -> (gyro_xyz, gravity_xyz)`` in the sensor's own frame and
units of rad/s (gyro; any units for gravity) and register it in ``make_imu``.
"""

from __future__ import annotations

import numpy as np


class _BodyFrameImu:
    """Rotates sensor readings into the body frame and normalizes gravity."""

    def __init__(self, rotation, gravity_points_up: bool):
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.gravity_sign = -1.0 if gravity_points_up else 1.0

    def read_sensor(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        gyro, gravity = self.read_sensor()
        gyro_b = self.rotation @ np.asarray(gyro, dtype=np.float64)
        gravity_b = self.gravity_sign * (self.rotation @ np.asarray(gravity, dtype=np.float64))
        norm = np.linalg.norm(gravity_b)
        if norm < 1e-6:
            raise RuntimeError("IMU returned a zero gravity vector (not calibrated or not ready yet)")
        return gyro_b.astype(np.float32), (gravity_b / norm).astype(np.float32)


class Bno055Imu(_BodyFrameImu):
    """Bosch BNO055 on I2C (``pip install adafruit-circuitpython-bno055``)."""

    def __init__(self, i2c_address: int, rotation, gravity_points_up: bool):
        super().__init__(rotation, gravity_points_up)
        import adafruit_bno055
        import board

        self.sensor = adafruit_bno055.BNO055_I2C(board.I2C(), address=i2c_address)

    def read_sensor(self):
        gyro = self.sensor.gyro  # rad/s
        gravity = self.sensor.gravity  # m/s^2
        if gyro is None or gravity is None or None in gyro or None in gravity:
            raise RuntimeError("BNO055 returned no data")
        return gyro, gravity


class LevelImu(_BodyFrameImu):
    """No IMU: always level and still. For bench tests only; never walk with it."""

    def __init__(self):
        super().__init__(np.eye(3), gravity_points_up=True)

    def read_sensor(self):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 9.81)


def make_imu(cfg: dict):
    kind = cfg.get("type", "none")
    if kind == "bno055":
        return Bno055Imu(int(cfg.get("i2c_address", 0x28)), cfg.get("rotation", np.eye(3)), cfg.get("gravity_points_up", True))
    if kind == "none":
        return LevelImu()
    raise ValueError(f"Unknown IMU type '{kind}' (use bno055 or none)")
