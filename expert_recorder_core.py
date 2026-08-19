#!/usr/bin/env python3
"""Read-only G1 expert-demonstration recording primitives.

This module deliberately has a very small Unitree SDK surface: the live
adapter imports only ``ChannelFactoryInitialize``, ``ChannelSubscriber`` and
the HG ``LowState_`` type.  It never creates a command channel or changes a
robot mode.

Raw DDS callbacks are copied into ordinary Python values immediately.  A
separate writer thread streams those values to JSONL, then creates a compact
NumPy training view when the operator stops an episode.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import socket
import threading
import time
from typing import Any, Callable, Iterable, Iterator

import numpy as np


SCHEMA_VERSION = 1
RAW_MOTOR_COUNT = 35
G1_29_DOF = 29
LOWSTATE_TOPIC = "rt/lowstate"
QUATERNION_ORDER = ("w", "x", "y", "z")

JOINT_NAMES_29 = (
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)

JOINT_GROUPS = {
    "left_leg": tuple(range(0, 6)),
    "right_leg": tuple(range(6, 12)),
    "waist": tuple(range(12, 15)),
    "left_arm": tuple(range(15, 22)),
    "right_arm": tuple(range(22, 29)),
}

# The first training/deployment version observes the full body but commands
# only the two seven-DOF arms.  Legs and waist remain controller-owned.
ARM_ACTION_MASK_29 = tuple(0 if index < 15 else 1 for index in range(G1_29_DOF))

DEFAULT_OBJECT_GEOMETRY = {
    "cup_height_m": 0.225,
    "cup_max_diameter_m": 0.090,
    "cup_holding_diameter_m": 0.075,
    "table_height_m": 0.745,
    "table_length_m": 0.55,
    "table_width_m": 0.65,
    "table_thickness_m": 0.030,
    "nominal_robot_to_cup_forward_m": 0.50,
}

CUP_MASSES_KG = {
    "none": 0.0,
    "empty": 0.1547,
    "filled_300ml": 0.4491,
}


def utc_iso_from_ns(unix_ns: int) -> str:
    return datetime.fromtimestamp(unix_ns / 1e9, tz=timezone.utc).isoformat()


def sanitize_component(value: str, fallback: str = "recording") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return cleaned[:80] or fallback


def _float_list(values: Iterable[Any], length: int, field: str) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != length:
        raise ValueError(f"{field} must contain {length} values")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{field} contains a non-finite value")
    return result


def _int_list(values: Iterable[Any], length: int, field: str) -> list[int]:
    result = [int(value) for value in values]
    if len(result) != length:
        raise ValueError(f"{field} must contain {length} values")
    return result


def lowstate_message_to_sample(
    message: Any,
    *,
    host_monotonic_ns: int | None = None,
    host_unix_ns: int | None = None,
) -> dict[str, Any]:
    """Deep-copy one HG LowState DDS object into JSON-safe primitives."""

    monotonic_ns = time.monotonic_ns() if host_monotonic_ns is None else int(host_monotonic_ns)
    unix_ns = time.time_ns() if host_unix_ns is None else int(host_unix_ns)
    motor_states = list(message.motor_state)
    if len(motor_states) < RAW_MOTOR_COUNT:
        raise ValueError(
            f"LowState has {len(motor_states)} motor slots; expected {RAW_MOTOR_COUNT}"
        )

    motors: list[dict[str, Any]] = []
    for index, motor in enumerate(motor_states[:RAW_MOTOR_COUNT]):
        numeric = {
            "q": float(motor.q),
            "dq": float(motor.dq),
            "ddq": float(motor.ddq),
            "tau_est": float(motor.tau_est),
            "voltage": float(motor.vol),
        }
        if not all(math.isfinite(value) for value in numeric.values()):
            raise ValueError(f"motor_state[{index}] contains a non-finite value")
        motors.append(
            {
                "mode": int(motor.mode),
                **numeric,
                "temperature": _int_list(
                    motor.temperature, 2, f"motor_state[{index}].temperature"
                ),
                "sensor": _int_list(motor.sensor, 2, f"motor_state[{index}].sensor"),
                "motorstate": int(motor.motorstate),
                "reserve": _int_list(motor.reserve, 4, f"motor_state[{index}].reserve"),
            }
        )

    imu = message.imu_state
    return {
        "schema_version": SCHEMA_VERSION,
        "host_monotonic_ns": monotonic_ns,
        "host_unix_ns": unix_ns,
        "lowstate": {
            "version": _int_list(message.version, 2, "version"),
            "mode_pr": int(message.mode_pr),
            "mode_machine": int(message.mode_machine),
            "tick": int(message.tick) & 0xFFFFFFFF,
            "imu": {
                "quaternion_wxyz": _float_list(imu.quaternion, 4, "imu.quaternion"),
                "gyroscope_rad_s": _float_list(imu.gyroscope, 3, "imu.gyroscope"),
                "accelerometer_m_s2": _float_list(
                    imu.accelerometer, 3, "imu.accelerometer"
                ),
                "rpy_rad": _float_list(imu.rpy, 3, "imu.rpy"),
                "temperature_raw": int(imu.temperature),
            },
            "motor_state": motors,
            "wireless_remote": _int_list(message.wireless_remote, 40, "wireless_remote"),
            "reserve": _int_list(message.reserve, 4, "reserve"),
            "crc": int(message.crc) & 0xFFFFFFFF,
        },
    }


def sample_is_finite(sample: dict[str, Any]) -> bool:
    try:
        lowstate = sample["lowstate"]
        imu = lowstate["imu"]
        values: list[float] = []
        values.extend(float(value) for value in imu["quaternion_wxyz"])
        values.extend(float(value) for value in imu["gyroscope_rad_s"])
        values.extend(float(value) for value in imu["accelerometer_m_s2"])
        values.extend(float(value) for value in imu["rpy_rad"])
        for motor in lowstate["motor_state"][:RAW_MOTOR_COUNT]:
            values.extend(
                float(motor[field])
                for field in ("q", "dq", "ddq", "tau_est", "voltage")
            )
        return len(lowstate["motor_state"]) >= RAW_MOTOR_COUNT and all(
            math.isfinite(value) for value in values
        )
    except (KeyError, TypeError, ValueError):
        return False


def make_synthetic_sample(
    sequence: int,
    *,
    rate_hz: float = 50.0,
    start_monotonic_ns: int | None = None,
    start_unix_ns: int | None = None,
) -> dict[str, Any]:
    """Create a deterministic 35-slot sample for demo mode and unit tests."""

    if rate_hz <= 0:
        raise ValueError("rate_hz must be positive")
    if start_monotonic_ns is None:
        start_monotonic_ns = time.monotonic_ns()
    if start_unix_ns is None:
        start_unix_ns = time.time_ns()
    elapsed = sequence / rate_hz
    offset_ns = int(elapsed * 1e9)
    motors: list[dict[str, Any]] = []
    for index in range(RAW_MOTOR_COUNT):
        moving = index >= 15 and index < 29
        phase = elapsed * 0.7 + index * 0.19
        q = 0.22 * math.sin(phase) if moving else 0.01 * math.sin(phase * 0.2)
        dq = 0.154 * math.cos(phase) if moving else 0.0014 * math.cos(phase * 0.2)
        motors.append(
            {
                "mode": 1,
                "q": q,
                "dq": dq,
                "ddq": 0.0,
                "tau_est": 0.08 * math.sin(phase + 0.4),
                "voltage": 47.0,
                "temperature": [38 + index % 5, 37 + index % 5],
                "sensor": [0, 0],
                "motorstate": 0,
                "reserve": [0, 0, 0, 0],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "host_monotonic_ns": start_monotonic_ns + offset_ns,
        "host_unix_ns": start_unix_ns + offset_ns,
        "lowstate": {
            "version": [0, 0],
            "mode_pr": 0,
            "mode_machine": 5,
            "tick": (100_000 + int(elapsed * 1000.0)) & 0xFFFFFFFF,
            "imu": {
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "gyroscope_rad_s": [0.0, 0.0, 0.0],
                "accelerometer_m_s2": [0.0, 0.0, 9.81],
                "rpy_rad": [0.0, 0.0, 0.0],
                "temperature_raw": 42,
            },
            "motor_state": motors,
            "wireless_remote": [0] * 40,
            "reserve": [0] * 4,
            "crc": 0,
        },
    }


def legacy_flat_row_to_sample(
    row: dict[str, Any],
    *,
    host_monotonic_ns: int | None = None,
    host_unix_ns: int | None = None,
) -> dict[str, Any]:
    """Convert the earlier flattened G1 logger format for offline replay."""

    monotonic_ns = time.monotonic_ns() if host_monotonic_ns is None else host_monotonic_ns
    if host_unix_ns is None:
        host_unix_ns = int(float(row.get("wall_time_unix", time.time())) * 1e9)
    sample = make_synthetic_sample(
        0, start_monotonic_ns=int(monotonic_ns), start_unix_ns=int(host_unix_ns)
    )
    lowstate = sample["lowstate"]
    lowstate["version"] = [int(row.get("low.version_0", 0)), int(row.get("low.version_1", 0))]
    lowstate["tick"] = int(row.get("low.tick", 0)) & 0xFFFFFFFF
    lowstate["mode_pr"] = int(row.get("low.mode_pr", 0))
    lowstate["mode_machine"] = int(row.get("low.mode_machine", 0))
    lowstate["crc"] = int(row.get("low.crc", 0)) & 0xFFFFFFFF
    imu = lowstate["imu"]
    imu["quaternion_wxyz"] = [
        float(row.get(f"low.imu.quaternion.{axis}", 0.0)) for axis in "wxyz"
    ]
    imu["gyroscope_rad_s"] = [
        float(row.get(f"low.imu.gyroscope.{axis}", 0.0)) for axis in "xyz"
    ]
    imu["accelerometer_m_s2"] = [
        float(row.get(f"low.imu.accelerometer.{axis}", 0.0)) for axis in "xyz"
    ]
    imu["rpy_rad"] = [
        float(row.get(f"low.imu.rpy.{name}", 0.0)) for name in ("roll", "pitch", "yaw")
    ]
    imu["temperature_raw"] = int(row.get("low.imu.temperature", 0))
    for index, name in enumerate(JOINT_NAMES_29):
        motor = lowstate["motor_state"][index]
        prefix = f"joint.{name}."
        motor["mode"] = int(row.get(prefix + "mode", 0))
        motor["q"] = float(row.get(prefix + "q", 0.0))
        motor["dq"] = float(row.get(prefix + "dq", 0.0))
        motor["ddq"] = float(row.get(prefix + "ddq", 0.0))
        motor["tau_est"] = float(row.get(prefix + "tau_est", 0.0))
        motor["temperature"] = [
            int(row.get(prefix + "temperature_0", 0)),
            int(row.get(prefix + "temperature_1", 0)),
        ]
        motor["voltage"] = float(row.get(prefix + "voltage", 0.0))
        motor["sensor"] = [
            int(row.get(prefix + "sensor_0", 0)),
            int(row.get(prefix + "sensor_1", 0)),
        ]
        motor["motorstate"] = int(row.get(prefix + "motorstate", 0))
    sample["source_replay"] = {
        "format": "legacy_flat_jsonl",
        "label": row.get("label"),
        "original_wall_time_unix": row.get("wall_time_unix"),
        "original_elapsed_s": row.get("elapsed_s"),
    }
    if not sample_is_finite(sample):
        raise ValueError("legacy row contains invalid numeric state")
    return sample


class LowStateMonitor:
    """Thread-safe latest-state, health, and pre-roll buffer."""

    def __init__(self, history_seconds: float = 4.0, sample_rate_hz: float = 50.0) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        maxlen = max(100, int(history_seconds * sample_rate_hz * 2.0))
        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._latest: dict[str, Any] | None = None
        self._sample_sink: Callable[[dict[str, Any]], None] | None = None
        self._sample_rate_hz = float(sample_rate_hz)
        self._sample_period_ns = int(1e9 / self._sample_rate_hz)
        self._sample_tolerance_ns = min(500_000, self._sample_period_ns // 20)
        self._next_sample_ns: int | None = None
        self._received = 0
        self._emitted = 0
        self._conversion_errors = 0
        self._tick_regressions = 0
        self._last_tick: int | None = None
        self._last_error: str | None = None

    def set_sample_sink(self, sink: Callable[[dict[str, Any]], None] | None) -> None:
        with self._lock:
            self._sample_sink = sink

    @property
    def sample_rate_hz(self) -> float:
        return self._sample_rate_hz

    def handle(self, message: Any) -> None:
        try:
            sample = lowstate_message_to_sample(message)
        except (AttributeError, TypeError, ValueError) as exc:
            with self._lock:
                self._conversion_errors += 1
                self._last_error = str(exc)
            return
        self.ingest_sample(sample)

    def ingest_sample(self, sample: dict[str, Any]) -> None:
        if not sample_is_finite(sample):
            with self._lock:
                self._conversion_errors += 1
                self._last_error = "sample contains invalid or non-finite fields"
            return
        tick = int(sample["lowstate"]["tick"]) & 0xFFFFFFFF
        timestamp_ns = int(sample["host_monotonic_ns"])
        with self._lock:
            self._received += 1
            sample["source_sequence"] = self._received
            if self._last_tick is not None and tick < self._last_tick:
                wrapped = self._last_tick >= 0xF0000000 and tick <= 0x0FFFFFFF
                if not wrapped:
                    self._tick_regressions += 1
            self._last_tick = tick
            self._latest = sample
            emit = (
                self._next_sample_ns is None
                or timestamp_ns >= self._next_sample_ns - self._sample_tolerance_ns
            )
            sink = None
            if emit:
                if self._next_sample_ns is None:
                    self._next_sample_ns = timestamp_ns + self._sample_period_ns
                else:
                    while self._next_sample_ns <= timestamp_ns + self._sample_tolerance_ns:
                        self._next_sample_ns += self._sample_period_ns
                self._emitted += 1
                sample["record_sequence"] = self._emitted
                sample["record_sample_rate_hz"] = self._sample_rate_hz
                self._history.append(sample)
                sink = self._sample_sink
            self._last_error = None
        if sink is not None:
            sink(sample)

    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest

    def pre_roll(self, seconds: float) -> list[dict[str, Any]]:
        cutoff = time.monotonic_ns() - max(0, int(seconds * 1e9))
        with self._lock:
            return [sample for sample in self._history if sample["host_monotonic_ns"] >= cutoff]

    def status(
        self,
        *,
        max_age_s: float = 0.25,
        warmup_seconds: float = 2.0,
        minimum_rate_hz: float = 20.0,
    ) -> dict[str, Any]:
        now_ns = time.monotonic_ns()
        with self._lock:
            latest = self._latest
            history = list(self._history)
            received = self._received
            emitted = self._emitted
            conversion_errors = self._conversion_errors
            tick_regressions = self._tick_regressions
            last_error = self._last_error
        if latest is None:
            return {
                "healthy": False,
                "reasons": ["waiting for rt/lowstate"],
                "latest": None,
                "age_s": None,
                "rate_hz": 0.0,
                "span_s": 0.0,
                "max_gap_s": None,
                "received": received,
                "emitted": emitted,
                "conversion_errors": conversion_errors,
                "tick_regressions": tick_regressions,
                "last_error": last_error,
            }
        timestamps = np.asarray(
            [int(sample["host_monotonic_ns"]) for sample in history], dtype=np.int64
        )
        if timestamps.size >= 2:
            gaps = np.diff(timestamps).astype(np.float64) / 1e9
            span_s = float((timestamps[-1] - timestamps[0]) / 1e9)
            rate_hz = float((timestamps.size - 1) / span_s) if span_s > 0 else 0.0
            max_gap_s = float(np.max(gaps))
        else:
            span_s, rate_hz, max_gap_s = 0.0, 0.0, None
        age_s = max(0.0, (now_ns - int(latest["host_monotonic_ns"])) / 1e9)
        reasons: list[str] = []
        if age_s > max_age_s:
            reasons.append(f"LowState stale ({age_s:.3f}s)")
        if span_s < warmup_seconds:
            reasons.append(f"warming up ({span_s:.1f}/{warmup_seconds:.1f}s)")
        if span_s >= min(0.5, warmup_seconds) and rate_hz < minimum_rate_hz:
            reasons.append(f"LowState rate low ({rate_hz:.1f}Hz)")
        if conversion_errors:
            reasons.append(f"conversion errors={conversion_errors}")
        if tick_regressions:
            reasons.append(f"tick regressions={tick_regressions}")
        return {
            "healthy": not reasons,
            "reasons": reasons,
            "latest": latest,
            "age_s": age_s,
            "rate_hz": rate_hz,
            "span_s": span_s,
            "max_gap_s": max_gap_s,
            "received": received,
            "emitted": emitted,
            "conversion_errors": conversion_errors,
            "tick_regressions": tick_regressions,
            "last_error": last_error,
        }


class DdsLowStateSource:
    """The sole live SDK adapter: one read-only ``rt/lowstate`` subscriber."""

    def __init__(self, interface: str, monitor: LowStateMonitor) -> None:
        self.interface = interface
        self.monitor = monitor
        self._subscriber: Any = None
        self._closed = False

    def start(self) -> None:
        if self._subscriber is not None:
            raise RuntimeError("DDS source is already started")
        try:
            socket.if_nametoindex(self.interface)
        except OSError as exc:
            raise RuntimeError(f"network interface does not exist: {self.interface}") from exc

        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        ChannelFactoryInitialize(0, self.interface)
        subscriber = ChannelSubscriber(LOWSTATE_TOPIC, LowState_)
        # queueLen=0 invokes our small copy callback directly and avoids the
        # SDK's internal bounded queue, whose overflow is otherwise silent.
        subscriber.Init(self.monitor.handle, 0)
        self._subscriber = subscriber

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._subscriber is not None:
            self._subscriber.Close()
            self._subscriber = None


class SyntheticLowStateSource:
    def __init__(self, monitor: LowStateMonitor, rate_hz: float = 50.0) -> None:
        self.monitor = monitor
        self.rate_hz = rate_hz
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="synthetic-lowstate", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        start_monotonic_ns = time.monotonic_ns()
        start_unix_ns = time.time_ns()
        sequence = 0
        period = 1.0 / self.rate_hz
        while not self._stop.is_set():
            deadline = start_monotonic_ns / 1e9 + sequence * period
            delay = deadline - time.monotonic()
            if delay > 0 and self._stop.wait(delay):
                break
            sample = make_synthetic_sample(
                sequence,
                rate_hz=self.rate_hz,
                start_monotonic_ns=start_monotonic_ns,
                start_unix_ns=start_unix_ns,
            )
            # Use the actual callback time for health while retaining a stable
            # synthetic robot trajectory.
            sample["host_monotonic_ns"] = time.monotonic_ns()
            sample["host_unix_ns"] = time.time_ns()
            self.monitor.ingest_sample(sample)
            sequence += 1

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class ReplayLowStateSource:
    """Replay either new nested JSONL or the earlier flat recorder format."""

    def __init__(
        self,
        path: Path,
        monitor: LowStateMonitor,
        rate_hz: float = 50.0,
        loop: bool = True,
    ) -> None:
        self.path = path
        self.monitor = monitor
        self.rate_hz = rate_hz
        self.loop = loop
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.path.is_file():
            raise RuntimeError(f"replay file not found: {self.path}")
        self._thread = threading.Thread(target=self._run, name="lowstate-replay", daemon=True)
        self._thread.start()

    def _rows(self) -> Iterator[dict[str, Any]]:
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {self.path}:{line_number}") from exc

    def _run(self) -> None:
        period = 1.0 / self.rate_hz
        while not self._stop.is_set():
            emitted = 0
            for row in self._rows():
                if self._stop.is_set():
                    return
                monotonic_ns = time.monotonic_ns()
                unix_ns = time.time_ns()
                if "lowstate" in row:
                    sample = deepcopy(row)
                    sample["source_replay"] = {
                        "format": "expert_recorder_jsonl",
                        "original_host_monotonic_ns": row.get("host_monotonic_ns"),
                        "original_host_unix_ns": row.get("host_unix_ns"),
                    }
                    sample["host_monotonic_ns"] = monotonic_ns
                    sample["host_unix_ns"] = unix_ns
                else:
                    sample = legacy_flat_row_to_sample(
                        row, host_monotonic_ns=monotonic_ns, host_unix_ns=unix_ns
                    )
                self.monitor.ingest_sample(sample)
                emitted += 1
                if self._stop.wait(period):
                    return
            if not self.loop or emitted == 0:
                return

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc


def validate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    count = len(samples)
    if count < 5:
        issues.append(f"too few samples ({count})")
    if not samples:
        return {
            "status": "REJECT",
            "issues": issues or ["empty episode"],
            "warnings": warnings,
            "sample_count": 0,
            "duration_s": 0.0,
            "measured_rate_hz": 0.0,
            "max_gap_s": None,
            "tick_regressions": 0,
            "duplicate_ticks": 0,
            "mode_transitions": 0,
            "quaternion_norm_min": None,
            "quaternion_norm_max": None,
        }

    timestamps = np.asarray([sample["host_monotonic_ns"] for sample in samples], dtype=np.int64)
    gaps = np.diff(timestamps).astype(np.float64) / 1e9
    if gaps.size and np.any(gaps <= 0):
        issues.append("host monotonic timestamps are not strictly increasing")
    duration_s = float((timestamps[-1] - timestamps[0]) / 1e9) if count > 1 else 0.0
    measured_rate_hz = float((count - 1) / duration_s) if duration_s > 0 else 0.0
    max_gap_s = float(np.max(gaps)) if gaps.size else None
    if max_gap_s is not None and max_gap_s > 0.100:
        warnings.append(f"maximum sample gap is {max_gap_s:.3f}s")
    if measured_rate_hz < 20.0 and duration_s >= 1.0:
        warnings.append(f"measured sample rate is only {measured_rate_hz:.1f}Hz")

    ticks = [int(sample["lowstate"]["tick"]) & 0xFFFFFFFF for sample in samples]
    tick_regressions = 0
    duplicate_ticks = 0
    for previous, current in zip(ticks, ticks[1:]):
        if current == previous:
            duplicate_ticks += 1
        elif current < previous and not (previous >= 0xF0000000 and current <= 0x0FFFFFFF):
            tick_regressions += 1
    if tick_regressions:
        issues.append(f"robot tick regressed {tick_regressions} times")
    if duplicate_ticks:
        warnings.append(f"robot tick repeated {duplicate_ticks} times")

    modes = [
        (int(sample["lowstate"]["mode_pr"]), int(sample["lowstate"]["mode_machine"]))
        for sample in samples
    ]
    mode_transitions = sum(current != previous for previous, current in zip(modes, modes[1:]))
    quaternion_norms: list[float] = []
    for index, sample in enumerate(samples):
        if not sample_is_finite(sample):
            issues.append(f"sample {index} has invalid or non-finite state")
            break
        quaternion = np.asarray(sample["lowstate"]["imu"]["quaternion_wxyz"], dtype=float)
        quaternion_norms.append(float(np.linalg.norm(quaternion)))
    quaternion_min = min(quaternion_norms) if quaternion_norms else None
    quaternion_max = max(quaternion_norms) if quaternion_norms else None
    if quaternion_min is not None and (quaternion_min < 0.90 or quaternion_max > 1.10):
        issues.append(
            f"IMU quaternion norm outside [0.90, 1.10]: {quaternion_min:.3f}..{quaternion_max:.3f}"
        )

    status = "REJECT" if issues else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "sample_count": count,
        "duration_s": duration_s,
        "measured_rate_hz": measured_rate_hz,
        "max_gap_s": max_gap_s,
        "tick_regressions": tick_regressions,
        "duplicate_ticks": duplicate_ticks,
        "mode_transitions": mode_transitions,
        "quaternion_norm_min": quaternion_min,
        "quaternion_norm_max": quaternion_max,
    }


def _motor_array(samples: list[dict[str, Any]], field: str, dtype: Any) -> np.ndarray:
    return np.asarray(
        [
            [sample["lowstate"]["motor_state"][index][field] for index in range(RAW_MOTOR_COUNT)]
            for sample in samples
        ],
        dtype=dtype,
    )


def build_training_npz(
    samples: list[dict[str, Any]],
    output_path: Path,
    *,
    future_horizon_s: float = 0.100,
    maximum_transition_gap_s: float = 0.080,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot build a trajectory from an empty episode")
    timestamps = np.asarray([sample["host_monotonic_ns"] for sample in samples], dtype=np.int64)
    q35 = _motor_array(samples, "q", np.float32)
    dq35 = _motor_array(samples, "dq", np.float32)
    ddq35 = _motor_array(samples, "ddq", np.float32)
    tau35 = _motor_array(samples, "tau_est", np.float32)
    mode35 = _motor_array(samples, "mode", np.uint8)
    voltage35 = _motor_array(samples, "voltage", np.float32)
    motorstate35 = _motor_array(samples, "motorstate", np.uint32)
    temperature35 = np.asarray(
        [
            [sample["lowstate"]["motor_state"][index]["temperature"] for index in range(RAW_MOTOR_COUNT)]
            for sample in samples
        ],
        dtype=np.int16,
    )
    sensor35 = np.asarray(
        [
            [sample["lowstate"]["motor_state"][index]["sensor"] for index in range(RAW_MOTOR_COUNT)]
            for sample in samples
        ],
        dtype=np.uint32,
    )
    q29, dq29, ddq29, tau29 = q35[:, :29], dq35[:, :29], ddq35[:, :29], tau35[:, :29]

    horizon_ns = int(future_horizon_s * 1e9)
    future_indices = np.searchsorted(timestamps, timestamps + horizon_ns, side="left")
    target_q29 = np.full_like(q29, np.nan, dtype=np.float32)
    target_valid = np.zeros(len(samples), dtype=bool)
    transition_break = np.zeros(max(0, len(samples) - 1), dtype=np.uint8)
    if len(samples) > 1:
        gaps_ns = np.diff(timestamps)
        modes = np.asarray(
            [
                (sample["lowstate"]["mode_pr"], sample["lowstate"]["mode_machine"])
                for sample in samples
            ],
            dtype=np.int32,
        )
        transition_break = (
            (gaps_ns <= 0)
            | (gaps_ns > int(maximum_transition_gap_s * 1e9))
            | np.any(modes[1:] != modes[:-1], axis=1)
        ).astype(np.uint8)
    break_prefix = np.concatenate(([0], np.cumsum(transition_break, dtype=np.int64)))
    tolerance_ns = int(0.060 * 1e9)
    for index, future_index in enumerate(future_indices):
        if future_index >= len(samples):
            continue
        actual_horizon = int(timestamps[future_index] - timestamps[index])
        if actual_horizon > horizon_ns + tolerance_ns:
            continue
        if break_prefix[future_index] - break_prefix[index] != 0:
            continue
        target_q29[index] = q29[future_index]
        target_valid[index] = True

    imu_quaternion = np.asarray(
        [sample["lowstate"]["imu"]["quaternion_wxyz"] for sample in samples], dtype=np.float32
    )
    imu_gyro = np.asarray(
        [sample["lowstate"]["imu"]["gyroscope_rad_s"] for sample in samples], dtype=np.float32
    )
    imu_accel = np.asarray(
        [sample["lowstate"]["imu"]["accelerometer_m_s2"] for sample in samples],
        dtype=np.float32,
    )
    imu_rpy = np.asarray(
        [sample["lowstate"]["imu"]["rpy_rad"] for sample in samples], dtype=np.float32
    )

    temporary = output_path.with_name(output_path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int32),
            joint_names29=np.asarray(JOINT_NAMES_29),
            quaternion_order=np.asarray(QUATERNION_ORDER),
            host_monotonic_ns=timestamps,
            host_unix_ns=np.asarray([sample["host_unix_ns"] for sample in samples], dtype=np.int64),
            source_sequence=np.asarray(
                [sample.get("source_sequence", index + 1) for index, sample in enumerate(samples)],
                dtype=np.uint64,
            ),
            record_sequence=np.asarray(
                [sample.get("record_sequence", index + 1) for index, sample in enumerate(samples)],
                dtype=np.uint64,
            ),
            robot_tick=np.asarray(
                [sample["lowstate"]["tick"] for sample in samples], dtype=np.uint32
            ),
            mode_pr=np.asarray(
                [sample["lowstate"]["mode_pr"] for sample in samples], dtype=np.uint8
            ),
            mode_machine=np.asarray(
                [sample["lowstate"]["mode_machine"] for sample in samples], dtype=np.uint8
            ),
            q35=q35,
            dq35=dq35,
            ddq35=ddq35,
            tau_est35=tau35,
            motor_mode35=mode35,
            temperature35x2=temperature35,
            voltage35=voltage35,
            sensor35x2=sensor35,
            motorstate35=motorstate35,
            q29=q29,
            dq29=dq29,
            ddq29=ddq29,
            tau_est29=tau29,
            imu_quaternion_wxyz=imu_quaternion,
            imu_gyroscope_rad_s=imu_gyro,
            imu_accelerometer_m_s2=imu_accel,
            imu_rpy_rad=imu_rpy,
            action_mask29=np.asarray(ARM_ACTION_MASK_29, dtype=np.uint8),
            target_q29=target_q29,
            target_valid=target_valid,
            transition_break=transition_break.astype(bool),
            future_horizon_s=np.asarray([future_horizon_s], dtype=np.float32),
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output_path)
    return {
        "future_horizon_s": future_horizon_s,
        "valid_target_rows": int(np.count_nonzero(target_valid)),
        "action_source": "derived_future_state",
        "controlled_joint_count": int(sum(ARM_ACTION_MASK_29)),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class EpisodeResult:
    path: Path
    validation_status: str
    sample_count: int
    duration_s: float


class EpisodeSession:
    """One streaming, crash-recoverable episode."""

    _SENTINEL = object()

    def __init__(
        self,
        partial_path: Path,
        final_path: Path,
        base_metadata: dict[str, Any],
        queue_size: int = 8192,
    ) -> None:
        self.partial_path = partial_path
        self.final_path = final_path
        self.base_metadata = deepcopy(base_metadata)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._counter_lock = threading.Lock()
        self._offered_samples = 0
        self._written_samples = 0
        self._duplicate_samples = 0
        self._queue_drops = 0
        self._writer_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False

    def start(self, pre_roll: Iterable[dict[str, Any]]) -> None:
        if self._started:
            raise RuntimeError("episode already started")
        self.partial_path.mkdir(parents=True, exist_ok=False)
        self._started = True
        self._thread = threading.Thread(target=self._writer, name="expert-jsonl-writer", daemon=True)
        self._thread.start()
        self.offer_event("recording_start", {"pre_roll_seconds": self.base_metadata["pre_roll_s"]})
        for sample in pre_roll:
            self.offer_sample(sample)

    def offer_sample(self, sample: dict[str, Any]) -> bool:
        if self._closed:
            return False
        try:
            self._queue.put_nowait(("sample", sample))
        except queue.Full:
            with self._counter_lock:
                self._queue_drops += 1
            return False
        with self._counter_lock:
            self._offered_samples += 1
        return True

    def offer_event(self, name: str, fields: dict[str, Any] | None = None) -> bool:
        if self._closed:
            return False
        event = {
            "event": name,
            "host_monotonic_ns": time.monotonic_ns(),
            "host_unix_ns": time.time_ns(),
            **(fields or {}),
        }
        try:
            self._queue.put_nowait(("event", event))
            return True
        except queue.Full:
            with self._counter_lock:
                self._queue_drops += 1
            return False

    def counters(self) -> dict[str, int]:
        with self._counter_lock:
            return {
                "offered_samples": self._offered_samples,
                "written_samples": self._written_samples,
                "duplicate_samples": self._duplicate_samples,
                "queue_drops": self._queue_drops,
                "queue_depth": self._queue.qsize(),
            }

    def _writer(self) -> None:
        sample_path = self.partial_path / "samples.jsonl"
        event_path = self.partial_path / "events.jsonl"
        last_sample_ns: int | None = None
        last_flush = time.monotonic()
        try:
            with sample_path.open("w", encoding="utf-8") as samples_stream, event_path.open(
                "w", encoding="utf-8"
            ) as events_stream:
                while True:
                    item = self._queue.get()
                    if item is self._SENTINEL:
                        break
                    kind, payload = item
                    if kind == "sample":
                        timestamp = int(payload["host_monotonic_ns"])
                        if last_sample_ns is not None and timestamp <= last_sample_ns:
                            with self._counter_lock:
                                self._duplicate_samples += 1
                            continue
                        samples_stream.write(
                            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                            + "\n"
                        )
                        last_sample_ns = timestamp
                        with self._counter_lock:
                            self._written_samples += 1
                    else:
                        events_stream.write(
                            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                            + "\n"
                        )
                    if time.monotonic() - last_flush >= 1.0:
                        samples_stream.flush()
                        events_stream.flush()
                        os.fsync(samples_stream.fileno())
                        os.fsync(events_stream.fileno())
                        last_flush = time.monotonic()
                samples_stream.flush()
                events_stream.flush()
                os.fsync(samples_stream.fileno())
                os.fsync(events_stream.fileno())
        except BaseException as exc:  # preserve the partial episode for diagnosis
            self._writer_error = exc

    def close(self, final_metadata: dict[str, Any]) -> EpisodeResult:
        if not self._started or self._closed:
            raise RuntimeError("episode is not open")
        self.offer_event("recording_stop", final_metadata)
        self._closed = True
        self._queue.put(self._SENTINEL)
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            if self._thread.is_alive():
                raise RuntimeError("episode writer did not stop")
        if self._writer_error is not None:
            raise RuntimeError(f"episode writer failed: {self._writer_error}")

        samples = list(iter_jsonl(self.partial_path / "samples.jsonl"))
        validation = validate_samples(samples)
        training = build_training_npz(samples, self.partial_path / "trajectory.npz")
        counters = self.counters()
        started_ns = int(samples[0]["host_unix_ns"]) if samples else time.time_ns()
        ended_ns = int(samples[-1]["host_unix_ns"]) if samples else started_ns
        metadata = {
            **self.base_metadata,
            **deepcopy(final_metadata),
            "schema_version": SCHEMA_VERSION,
            "started_at_utc": utc_iso_from_ns(started_ns),
            "ended_at_utc": utc_iso_from_ns(ended_ns),
            "joint_names29": list(JOINT_NAMES_29),
            "joint_groups": {name: list(indices) for name, indices in JOINT_GROUPS.items()},
            "quaternion_order": list(QUATERNION_ORDER),
            "raw_motor_slots": RAW_MOTOR_COUNT,
            "physical_joint_slots": G1_29_DOF,
            "action_mask29": list(ARM_ACTION_MASK_29),
            "controller_owner29": ["balance_controller"] * 15
            + ["manipulation_policy"] * 14,
            "topics_read": [LOWSTATE_TOPIC],
            "topics_written": [],
            "units": {
                "q": "rad",
                "dq": "rad/s",
                "ddq": "rad/s^2 (raw SDK field; may be unavailable)",
                "tau_est": "N*m estimated motor torque; not command/contact force",
                "voltage": "V",
                "imu_gyroscope": "rad/s",
                "imu_accelerometer": "m/s^2",
            },
            "writer": counters,
            "validation": validation,
            "training_export": training,
        }
        metadata_path = self.partial_path / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        files = ("samples.jsonl", "events.jsonl", "trajectory.npz", "metadata.json")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "files": {
                name: {
                    "sha256": sha256_file(self.partial_path / name),
                    "bytes": (self.partial_path / name).stat().st_size,
                }
                for name in files
            },
        }
        (self.partial_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(self.partial_path, self.final_path)
        return EpisodeResult(
            self.final_path,
            validation["status"],
            validation["sample_count"],
            validation["duration_s"],
        )


class EpisodeStore:
    def __init__(self, output_root: Path, task_label: str, interface: str) -> None:
        self.output_root = output_root.expanduser().resolve()
        self.task_label = sanitize_component(task_label, "reach_hold_lift")
        self.interface = interface
        self._lock = threading.Lock()
        self._session_dir: Path | None = None

    def _ensure_session_dir(self) -> Path:
        if self._session_dir is not None:
            return self._session_dir
        task_dir = self.output_root / self.task_label
        task_dir.mkdir(parents=True, exist_ok=True)
        base = datetime.now().strftime("session_%Y%m%d_%H%M%S")
        for suffix in range(1000):
            name = base if suffix == 0 else f"{base}_{suffix:02d}"
            candidate = task_dir / name
            try:
                candidate.mkdir()
            except FileExistsError:
                continue
            self._session_dir = candidate
            return candidate
        raise RuntimeError("could not allocate a unique recording session")

    def open_episode(
        self, metadata: dict[str, Any], pre_roll: Iterable[dict[str, Any]]
    ) -> EpisodeSession:
        with self._lock:
            session_dir = self._ensure_session_dir()
            for number in range(1, 1_000_000):
                stem = f"episode_{number:06d}"
                final_path = session_dir / stem
                partial_path = session_dir / f"{stem}.partial"
                if not final_path.exists() and not partial_path.exists():
                    break
            else:
                raise RuntimeError("could not allocate an episode number")
            base_metadata = {
                **deepcopy(metadata),
                "robot": "Unitree G1 29DOF",
                "interface": self.interface,
                "episode_name": stem,
            }
            episode = EpisodeSession(partial_path, final_path, base_metadata)
            episode.start(pre_roll)
            return episode


class RecorderController:
    """Own Start/Stop state without owning any robot mode."""

    def __init__(
        self,
        monitor: LowStateMonitor,
        store: EpisodeStore,
        *,
        pre_roll_s: float = 2.0,
        post_roll_s: float = 1.0,
        warmup_s: float = 2.0,
        max_age_s: float = 0.25,
    ) -> None:
        self.monitor = monitor
        self.store = store
        self.pre_roll_s = pre_roll_s
        self.post_roll_s = post_roll_s
        self.warmup_s = warmup_s
        self.max_age_s = max_age_s
        self._lock = threading.Lock()
        self._state = "idle"
        self._episode: EpisodeSession | None = None
        self._last_result: EpisodeResult | None = None
        self._last_error: str | None = None
        self._stop_thread: threading.Thread | None = None
        self.monitor.set_sample_sink(self.ingest)

    def state(self) -> dict[str, Any]:
        with self._lock:
            episode = self._episode
            return {
                "state": self._state,
                "last_result": self._last_result,
                "last_error": self._last_error,
                "episode_path": episode.partial_path if episode is not None else None,
                "writer": episode.counters() if episode is not None else None,
            }

    def _validate_metadata(self, metadata: dict[str, Any]) -> None:
        regime = str(metadata.get("collection_control_regime", ""))
        support = str(metadata.get("mechanical_support", ""))
        if regime == "whole_body_zero_torque_supported" and support in {"", "none"}:
            raise ValueError("whole-body Zero Torque recording requires harness or rigid support")

    def start(self, metadata: dict[str, Any]) -> Path:
        self._validate_metadata(metadata)
        health = self.monitor.status(max_age_s=self.max_age_s, warmup_seconds=self.warmup_s)
        if not health["healthy"]:
            raise RuntimeError("LowState is not healthy: " + "; ".join(health["reasons"]))
        with self._lock:
            if self._state != "idle":
                raise RuntimeError(f"cannot start while recorder state is {self._state}")
            self._state = "starting"
            self._last_error = None
        try:
            base_metadata = {
                **deepcopy(metadata),
                "pre_roll_s": self.pre_roll_s,
                "post_roll_s": self.post_roll_s,
                "record_sample_rate_hz": self.monitor.sample_rate_hz,
                "object_geometry": deepcopy(DEFAULT_OBJECT_GEOMETRY),
                "action_source": "derived_future_state",
                "action_horizon_s": 0.100,
                "notes_on_actions": (
                    "LowState is observation data. Arm position targets are derived offline; "
                    "tau_est is never used as an action."
                ),
            }
            episode = self.store.open_episode(base_metadata, self.monitor.pre_roll(self.pre_roll_s))
            with self._lock:
                self._episode = episode
                self._state = "recording"
            return episode.partial_path
        except BaseException:
            with self._lock:
                self._state = "idle"
            raise

    def ingest(self, sample: dict[str, Any]) -> None:
        with self._lock:
            episode = self._episode if self._state in {"recording", "stopping"} else None
        if episode is not None:
            episode.offer_sample(sample)

    def mark(self, phase: str) -> bool:
        with self._lock:
            episode = self._episode if self._state == "recording" else None
        return episode.offer_event("phase", {"phase": phase}) if episode is not None else False

    def request_stop(
        self,
        final_metadata: dict[str, Any],
        *,
        post_roll_s: float | None = None,
    ) -> None:
        with self._lock:
            if self._state != "recording" or self._episode is None:
                raise RuntimeError("recorder is not recording")
            self._state = "stopping"
            episode = self._episode
            episode.offer_event("stop_requested", final_metadata)
        delay = self.post_roll_s if post_roll_s is None else max(0.0, float(post_roll_s))
        self._stop_thread = threading.Thread(
            target=self._finish_after_delay,
            args=(episode, deepcopy(final_metadata), delay),
            name="expert-episode-finalizer",
            daemon=True,
        )
        self._stop_thread.start()

    def _finish_after_delay(
        self, episode: EpisodeSession, final_metadata: dict[str, Any], delay: float
    ) -> None:
        if delay > 0:
            time.sleep(delay)
        with self._lock:
            if self._episode is not episode:
                return
            self._state = "finalizing"
            self._episode = None
        try:
            result = episode.close(final_metadata)
            with self._lock:
                self._last_result = result
                self._last_error = None
        except BaseException as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._state = "idle"

    def wait_until_idle(self, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.state()["state"] == "idle":
                return True
            time.sleep(0.02)
        return False

    def shutdown(self) -> None:
        state = self.state()["state"]
        if state == "recording":
            self.request_stop(
                {"outcome": "aborted", "interrupted": True, "stop_reason": "application_shutdown"},
                post_roll_s=0.0,
            )
        self.wait_until_idle(30.0)
