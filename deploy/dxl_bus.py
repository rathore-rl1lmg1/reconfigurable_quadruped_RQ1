"""Dynamixel Protocol 1.0 bus for RQ1's mixed servos (AX-12A, MX-28, MX-64, MX-106).

AX and MX (Protocol 1.0 firmware) share the addresses used here: torque enable 24, goal position 30, moving
speed 32, torque limit 34, present position 36 and present speed 38. They differ in resolution and in the
position-controller registers 26-29 (AX: compliance margins/slopes; MX: D, I, P gains).
``FakeBus`` has the same interface and needs no hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ADDR_TORQUE_ENABLE = 24
ADDR_26 = 26  # AX: CW compliance margin   MX: D gain
ADDR_27 = 27  # AX: CCW compliance margin  MX: I gain
ADDR_28 = 28  # AX: CW compliance slope    MX: P gain
ADDR_29 = 29  # AX: CCW compliance slope   MX: (reserved)
ADDR_GOAL_POSITION = 30
ADDR_MOVING_SPEED = 32
ADDR_TORQUE_LIMIT = 34
ADDR_PRESENT_POSITION = 36  # 2 bytes, followed by present speed (38, 2 bytes)


@dataclass(frozen=True)
class ServoModel:
    name: str
    max_tick: int  # ticks over the full range
    range_deg: float
    rpm_per_speed_unit: float

    @property
    def rad_per_tick(self) -> float:
        return math.radians(self.range_deg) / self.max_tick

    @property
    def center_tick(self) -> int:
        return (self.max_tick + 1) // 2

    @property
    def is_mx(self) -> bool:
        return self.name.startswith("mx")


MODELS = {
    "ax12": ServoModel("ax12", 1023, 300.0, 0.111),
    "mx28": ServoModel("mx28", 4095, 360.0, 0.114),
    "mx64": ServoModel("mx64", 4095, 360.0, 0.114),
    "mx106": ServoModel("mx106", 4095, 360.0, 0.114),
}


def speed_to_rad_s(raw: int, model: ServoModel) -> float:
    """Present-speed register to servo rad/s, increasing ticks positive (bit 10 set = clockwise)."""
    magnitude = (raw & 0x3FF) * model.rpm_per_speed_unit * 2.0 * math.pi / 60.0
    return -magnitude if raw & 0x400 else magnitude


class DxlBus:
    def __init__(self, port: str, baudrate: int, ids: list[int], models: list[ServoModel]):
        import dynamixel_sdk as dxl

        self._dxl = dxl
        self.ids = list(ids)
        self.models = list(models)
        self._port = dxl.PortHandler(port)
        self._packet = dxl.PacketHandler(1.0)
        if not self._port.openPort():
            raise RuntimeError(f"Could not open {port}. Check the cable and that you are in the 'dialout' group.")
        if not self._port.setBaudRate(baudrate):
            self._port.closePort()
            raise RuntimeError(f"Could not set {baudrate} baud on {port}")
        self._sync_goal = dxl.GroupSyncWrite(self._port, self._packet, ADDR_GOAL_POSITION, 2)

    def close(self) -> None:
        self._port.closePort()

    def _check(self, result: int, error: int, servo_id: int) -> None:
        if result != self._dxl.COMM_SUCCESS:
            raise RuntimeError(f"Servo {servo_id}: {self._packet.getTxRxResult(result)}")
        if error:
            raise RuntimeError(f"Servo {servo_id}: {self._packet.getRxPacketError(error)}")

    def _write1(self, servo_id: int, address: int, value: int) -> None:
        self._check(*self._packet.write1ByteTxRx(self._port, servo_id, address, int(value)), servo_id)

    def _write2(self, servo_id: int, address: int, value: int) -> None:
        self._check(*self._packet.write2ByteTxRx(self._port, servo_id, address, int(value)), servo_id)

    def missing_ids(self) -> list[int]:
        missing = []
        for servo_id in self.ids:
            _, result, _ = self._packet.ping(self._port, servo_id)
            if result != self._dxl.COMM_SUCCESS:
                missing.append(servo_id)
        return missing

    def configure(self, torque_limit: int, ax_cfg: dict, mx_cfg: dict) -> None:
        """Torque limit for all; AX compliance margin/slope, or MX P/I/D gains."""
        for servo_id, model in zip(self.ids, self.models):
            self._write2(servo_id, ADDR_TORQUE_LIMIT, torque_limit)
            if model.is_mx:
                self._write1(servo_id, ADDR_26, int(mx_cfg["d_gain"]))
                self._write1(servo_id, ADDR_27, int(mx_cfg["i_gain"]))
                self._write1(servo_id, ADDR_28, int(mx_cfg["p_gain"]))
            else:
                for address in (ADDR_26, ADDR_27):
                    self._write1(servo_id, address, int(ax_cfg["compliance_margin"]))
                for address in (ADDR_28, ADDR_29):
                    self._write1(servo_id, address, int(ax_cfg["compliance_slope"]))

    def set_speed(self, raw_speed: int) -> None:
        """Moving speed for every servo: 1-1023 (~0.11 rpm each), 0 = maximum."""
        for servo_id in self.ids:
            self._write2(servo_id, ADDR_MOVING_SPEED, raw_speed)

    def set_torque(self, enabled: bool) -> None:
        for servo_id in self.ids:
            self._write1(servo_id, ADDR_TORQUE_ENABLE, int(enabled))

    def read(self) -> tuple[list[int], list[float]]:
        """Present ticks and speeds (servo rad/s, increasing ticks positive), in ``ids`` order."""
        ticks, speeds = [], []
        for servo_id, model in zip(self.ids, self.models):
            value, result, error = self._packet.read4ByteTxRx(self._port, servo_id, ADDR_PRESENT_POSITION)
            self._check(result, error, servo_id)
            ticks.append(value & 0xFFFF)
            speeds.append(speed_to_rad_s((value >> 16) & 0xFFFF, model))
        return ticks, speeds

    def write_goal_ticks(self, ticks: list[int]) -> None:
        """All goal positions in one sync-write packet (each clamped to its model's range)."""
        self._sync_goal.clearParam()
        for servo_id, model, tick in zip(self.ids, self.models, ticks):
            tick = max(0, min(model.max_tick, int(round(tick))))
            self._sync_goal.addParam(servo_id, [tick & 0xFF, (tick >> 8) & 0xFF])
        result = self._sync_goal.txPacket()
        if result != self._dxl.COMM_SUCCESS:
            raise RuntimeError(f"Sync write failed: {self._packet.getTxRxResult(result)}")


class FakeBus:
    """Stand-in for ``DxlBus`` without hardware: every servo reaches its goal instantly."""

    def __init__(self, ids: list[int], models: list[ServoModel], start_ticks: list[int] | None = None, dt: float = 0.02):
        self.ids = list(ids)
        self.models = list(models)
        self.ticks = list(start_ticks) if start_ticks else [m.center_tick for m in models]
        self._last = list(self.ticks)
        self._dt = dt

    def close(self) -> None:
        pass

    def missing_ids(self) -> list[int]:
        return []

    def configure(self, *args, **kwargs) -> None:
        pass

    def set_speed(self, raw_speed: int) -> None:
        pass

    def set_torque(self, enabled: bool) -> None:
        pass

    def read(self) -> tuple[list[int], list[float]]:
        speeds = [(t - p) * m.rad_per_tick / self._dt for t, p, m in zip(self.ticks, self._last, self.models)]
        self._last = list(self.ticks)
        return list(self.ticks), speeds

    def write_goal_ticks(self, ticks: list[int]) -> None:
        self.ticks = [max(0, min(m.max_tick, int(round(t)))) for t, m in zip(ticks, self.models)]
