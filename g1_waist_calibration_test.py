#!/usr/bin/env python3
"""Dry-run-first, guarded waist calibration probe for a Unitree G1 29-DoF.

The executable path uses only Unitree's high-level ``rt/arm_sdk`` overlay for
motor commands.  It holds every upper-body slot (12..28) from one freshly
captured pose, uses slot 29 for ownership, and never writes leg slots 0..11.

The fixed calibration sequence is deliberately small and cannot be enlarged
from the command line::

    yaw   +5 deg -> baseline -> -5 deg -> baseline
    roll  +2 deg -> baseline -> -2 deg -> baseline
    pitch +2 deg -> baseline -> -2 deg -> baseline

Without ``--execute`` this module imports no Unitree SDK package, initializes
no DDS channel, performs no RPC, and sends no robot command.
"""

from __future__ import annotations

import argparse
import math
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import g1_left_arm_lift_test as arm_base


ARM_TOPIC = arm_base.ARM_TOPIC
LOWSTATE_TOPIC = arm_base.LOWSTATE_TOPIC
ARM_ACTION_SERVICE = arm_base.ARM_ACTION_SERVICE
DEFAULT_SDK_ROOT = arm_base.DEFAULT_SDK_ROOT

UPPER_BODY_JOINTS = arm_base.UPPER_BODY_JOINTS
WEIGHT_SLOT = arm_base.WEIGHT_SLOT
JOINT_NAMES = arm_base.JOINT_NAMES
JOINT_LIMITS_RAD = arm_base.JOINT_LIMITS_RAD

WAIST_YAW = 12
WAIST_ROLL = 13
WAIST_PITCH = 14
WAIST_JOINTS = (WAIST_YAW, WAIST_ROLL, WAIST_PITCH)
REQUIRED_FSM = 4

AXIS_DELTA_RAD = {
    WAIST_YAW: math.radians(5.0),
    WAIST_ROLL: math.radians(2.0),
    WAIST_PITCH: math.radians(2.0),
}

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
MAX_COMMAND_SPEED_RAD_S = 0.05
MAX_COMMAND_STEP_RAD = 0.001
HOLD_SECONDS = 0.3
ACQUIRE_SECONDS = 5.0
OWNERSHIP_HOLD_SECONDS = 0.5
RELEASE_SECONDS = 3.0
MAX_LOOP_LAG_S = 0.05
MAX_FEEDBACK_AGE_S = 0.12
MAX_OBSERVED_WAIST_SPEED_RAD_S = 0.15
MAX_TRACKING_ERROR_RAD = math.radians(4.0)
FINAL_TRACKING_TOLERANCE_RAD = math.radians(1.0)
TARGET_LIMIT_MARGIN_RAD = 0.08
FEEDBACK_LIMIT_TOLERANCE_RAD = 0.05
COMPETING_STREAM_OBSERVE_SECONDS = 1.0

# Conservative software stops for this small probe.  They are intentionally
# below the URDF effort limits and are checked both absolutely and relative to
# the freshly captured baseline torque.
MAX_WAIST_TORQUE_NM = {
    WAIST_YAW: 40.0,
    WAIST_ROLL: 25.0,
    WAIST_PITCH: 25.0,
}
MAX_WAIST_TORQUE_RISE_NM = {
    WAIST_YAW: 15.0,
    WAIST_ROLL: 10.0,
    WAIST_PITCH: 10.0,
}

CONFIRMATION = "CALIBRATE G1 WAIST IN FSM 4"


# These helpers have already been exercised by the guarded arm probe.  They
# are generic SDK/import/service utilities and do not encode an arm trajectory.
validate_interface = arm_base.validate_interface
resolve_sdk_root = arm_base.resolve_sdk_root
verify_sdk_origin = arm_base.verify_sdk_origin
load_official_sdk = arm_base.load_official_sdk
get_fsm_mode = arm_base.get_fsm_mode
find_service_status = arm_base.find_service_status
set_factory_arm_service = arm_base.set_factory_arm_service
check_ai_ownership = arm_base.check_ai_ownership
ArmCommandObserver = arm_base.ArmCommandObserver
RobotState = arm_base.RobotState


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def smoothstep(value: float) -> float:
    value = clamp01(value)
    return value * value * (3.0 - 2.0 * value)


def validate_upper_pose(
    values: Iterable[float], *, waist_margin: bool = False
) -> tuple[float, ...]:
    """Validate all 17 positions, with an optional waist hard-stop margin."""

    pose = tuple(float(value) for value in values)
    if len(pose) != len(UPPER_BODY_JOINTS) or not all(
        math.isfinite(value) for value in pose
    ):
        raise ValueError("upper-body pose must contain 17 finite values")
    for local, joint in enumerate(UPPER_BODY_JOINTS):
        lower, upper = JOINT_LIMITS_RAD[joint]
        margin = TARGET_LIMIT_MARGIN_RAD if waist_margin and joint in WAIST_JOINTS else 0.0
        if not lower + margin <= pose[local] <= upper - margin:
            raise ValueError(
                f"{JOINT_NAMES[joint]} target {pose[local]:+.4f}rad is outside "
                f"the allowed [{lower + margin:+.4f}, {upper - margin:+.4f}]rad"
            )
    return pose


def build_axis_target(
    baseline_upper_q: Iterable[float], joint: int, delta_rad: float
) -> tuple[float, ...]:
    """Return a baseline-relative target that changes exactly one waist axis."""

    baseline = validate_upper_pose(baseline_upper_q, waist_margin=True)
    if joint not in WAIST_JOINTS:
        raise ValueError(f"joint {joint} is not a waist axis")
    if not math.isfinite(delta_rad):
        raise ValueError("waist delta must be finite")
    if abs(delta_rad) > AXIS_DELTA_RAD[joint] + 1e-12:
        raise ValueError(
            f"{JOINT_NAMES[joint]} delta exceeds the fixed calibration envelope"
        )
    target = list(baseline)
    target[joint - UPPER_BODY_JOINTS[0]] += delta_rad
    return validate_upper_pose(target, waist_margin=True)


def automatic_duration(initial: Iterable[float], target: Iterable[float]) -> float:
    """Choose a 0.1-second-aligned duration under the speed/step limits."""

    start = validate_upper_pose(initial, waist_margin=True)
    goal = validate_upper_pose(target, waist_margin=True)
    peak_delta = max(abs(a - b) for a, b in zip(start, goal))
    if peak_delta <= 0.0:
        raise ValueError("calibration path endpoints must differ")
    # Cubic smoothstep's maximum derivative is 1.5 times its mean derivative.
    speed_duration = 1.5 * peak_delta / MAX_COMMAND_SPEED_RAD_S
    step_duration = 1.5 * peak_delta * CONTROL_DT / MAX_COMMAND_STEP_RAD
    duration = max(speed_duration, step_duration)
    return math.ceil(duration * 10.0 - 1e-12) / 10.0


def smooth_path(
    initial: Iterable[float], target: Iterable[float], duration: float
) -> tuple[tuple[float, ...], ...]:
    start = validate_upper_pose(initial, waist_margin=True)
    goal = validate_upper_pose(target, waist_margin=True)
    if not math.isfinite(duration) or not 0.1 <= duration <= 8.0:
        raise ValueError("duration must be finite and within [0.1, 8] seconds")
    steps = max(2, math.ceil(duration * CONTROL_HZ))
    result: list[tuple[float, ...]] = []
    for step in range(steps + 1):
        ratio = smoothstep(step / steps)
        pose = tuple(a + (b - a) * ratio for a, b in zip(start, goal))
        if result:
            peak_step = max(abs(a - b) for a, b in zip(result[-1], pose))
            if peak_step > MAX_COMMAND_STEP_RAD + 1e-12:
                raise ValueError(
                    f"duration is too short: command step {peak_step:.6f}rad exceeds "
                    f"{MAX_COMMAND_STEP_RAD:.6f}rad"
                )
        result.append(pose)
    return tuple(result)


@dataclass(frozen=True)
class CalibrationPhase:
    label: str
    joint: int
    target_upper_q: tuple[float, ...]
    path: tuple[tuple[float, ...], ...]
    duration: float
    hold_seconds: float = HOLD_SECONDS


def build_calibration_phases(
    baseline_upper_q: Iterable[float],
) -> tuple[CalibrationPhase, ...]:
    """Build +/baseline/-/baseline for yaw, then roll, then pitch."""

    baseline = validate_upper_pose(baseline_upper_q, waist_margin=True)
    phases: list[CalibrationPhase] = []
    current = baseline
    for joint in WAIST_JOINTS:
        magnitude = AXIS_DELTA_RAD[joint]
        for suffix, delta in (
            ("positive", magnitude),
            ("baseline", 0.0),
            ("negative", -magnitude),
            ("baseline", 0.0),
        ):
            target = baseline if delta == 0.0 else build_axis_target(baseline, joint, delta)
            duration = automatic_duration(current, target)
            phases.append(
                CalibrationPhase(
                    label=f"{JOINT_NAMES[joint]} {suffix}",
                    joint=joint,
                    target_upper_q=target,
                    path=smooth_path(current, target, duration),
                    duration=duration,
                )
            )
            current = target
    if current != baseline:
        raise AssertionError("calibration sequence must finish at its captured baseline")
    return tuple(phases)


class LowStateMonitor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._state: RobotState | None = None

    def handle(self, message: Any) -> None:
        motors = message.motor_state
        state = RobotState(
            upper_q=tuple(float(motors[joint].q) for joint in UPPER_BODY_JOINTS),
            upper_dq=tuple(float(motors[joint].dq) for joint in UPPER_BODY_JOINTS),
            upper_tau=tuple(float(motors[joint].tau_est) for joint in UPPER_BODY_JOINTS),
            all_q=tuple(float(motors[joint].q) for joint in range(29)),
            all_dq=tuple(float(motors[joint].dq) for joint in range(29)),
            mode_machine=int(message.mode_machine),
            timestamp=time.monotonic(),
        )
        with self._lock:
            self._state = state
        self._ready.set()

    def get(self) -> RobotState | None:
        with self._lock:
            return self._state

    def wait(self, timeout: float = 5.0) -> RobotState:
        if not self._ready.wait(timeout):
            raise RuntimeError(f"no {LOWSTATE_TOPIC} feedback within {timeout:.1f}s")
        return require_fresh_state(self)


def require_fresh_state(
    monitor: LowStateMonitor,
    expected_mode_machine: int | None = None,
    *,
    enforce_waist_speed: bool = True,
) -> RobotState:
    state = monitor.get()
    if state is None:
        raise RuntimeError("robot feedback is unavailable")
    if time.monotonic() - state.timestamp > MAX_FEEDBACK_AGE_S:
        raise RuntimeError("lowstate feedback is stale")
    values = state.upper_q + state.upper_dq + state.upper_tau + state.all_q + state.all_dq
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("lowstate feedback contains a non-finite value")
    for local, joint in enumerate(UPPER_BODY_JOINTS):
        lower, upper = JOINT_LIMITS_RAD[joint]
        q = state.upper_q[local]
        if not lower - FEEDBACK_LIMIT_TOLERANCE_RAD <= q <= upper + FEEDBACK_LIMIT_TOLERANCE_RAD:
            raise RuntimeError(f"{JOINT_NAMES[joint]} feedback is outside its joint limit")
    if expected_mode_machine is not None and state.mode_machine != expected_mode_machine:
        raise RuntimeError(
            f"mode_machine changed {expected_mode_machine} -> {state.mode_machine}"
        )
    speeds = {joint: abs(state.upper_dq[joint - 12]) for joint in WAIST_JOINTS}
    fastest_joint = max(speeds, key=speeds.get)
    if enforce_waist_speed and speeds[fastest_joint] > MAX_OBSERVED_WAIST_SPEED_RAD_S:
        raise RuntimeError(
            f"{JOINT_NAMES[fastest_joint]} feedback speed is too high: "
            f"{speeds[fastest_joint]:.3f}rad/s"
        )
    return state


def wait_for_upper_body_settle(
    monitor: LowStateMonitor,
    expected_mode_machine: int,
    *,
    stable_seconds: float = 0.5,
    timeout: float = 4.0,
) -> RobotState:
    deadline = time.monotonic() + timeout
    stable_since: float | None = None
    latest: RobotState | None = None
    while time.monotonic() < deadline:
        latest = require_fresh_state(
            monitor, expected_mode_machine, enforce_waist_speed=False
        )
        now = time.monotonic()
        if max(abs(value) for value in latest.upper_dq) <= 0.20:
            if stable_since is None:
                stable_since = now
            elif now - stable_since >= stable_seconds:
                return latest
        else:
            stable_since = None
        time.sleep(CONTROL_DT)
    observed = None if latest is None else max(abs(value) for value in latest.upper_dq)
    raise RuntimeError(
        f"upper body did not settle for {stable_seconds:.1f}s after service handoff; "
        f"last max speed={observed}"
    )


def verify_factory_fsm(client: Any) -> tuple[int, int]:
    """Require locked standing FSM 4 and a static factory controller."""

    code, value = client.GetFsmId()
    if int(code) != 0 or value is None:
        raise RuntimeError(f"GetFsmId failed: code={code}, value={value}")
    fsm = int(value)
    if fsm != REQUIRED_FSM:
        raise RuntimeError(f"FSM {REQUIRED_FSM} is required, but current FSM is {fsm}")
    mode_code, fsm_mode = get_fsm_mode(client)
    if mode_code != 0 or fsm_mode != 0:
        raise RuntimeError(
            f"a static factory controller (fsm_mode 0) is required; "
            f"code={mode_code}, fsm_mode={fsm_mode}"
        )
    return fsm, int(fsm_mode)


def verify_factory_context(switcher: Any, loco: Any) -> tuple[int, int]:
    check_ai_ownership(switcher)
    return verify_factory_fsm(loco)


def require_factory_arm_service_status(client: Any) -> int:
    status = find_service_status(client)
    if status is None:
        raise RuntimeError(f"factory {ARM_ACTION_SERVICE} service is not listed")
    return status


def configure_message(
    message: Any, target_upper_q: Iterable[float], weight: float
) -> None:
    target = validate_upper_pose(target_upper_q, waist_margin=True)
    for local, joint in enumerate(UPPER_BODY_JOINTS):
        command = message.motor_cmd[joint]
        # Official arm_sdk leaves LowCmd.mode_machine and MotorCmd.mode at the
        # generated defaults.  Slot 29 is the only ownership control.
        command.q = target[local]
        command.dq = 0.0
        command.tau = 0.0
        command.kp = 60.0
        command.kd = 1.5
    message.motor_cmd[WEIGHT_SLOT].q = clamp01(weight)


def write_command(
    publisher: Any,
    message: Any,
    crc: Any,
    target: tuple[float, ...],
    weight: float,
) -> None:
    configure_message(message, target, weight)
    message.crc = crc.Crc(message)
    if not publisher.Write(message, 0.05):
        raise RuntimeError(f"DDS write failed or timed out on {ARM_TOPIC}")


def guard_tracking(
    state: RobotState,
    commanded: tuple[float, ...],
    baseline_tau: tuple[float, float, float],
    weight: float,
) -> None:
    commanded = validate_upper_pose(commanded, waist_margin=True)
    if weight >= 0.5:
        errors = {
            joint: abs(state.upper_q[joint - 12] - commanded[joint - 12])
            for joint in WAIST_JOINTS
        }
        worst = max(errors, key=errors.get)
        if errors[worst] > MAX_TRACKING_ERROR_RAD:
            raise RuntimeError(
                f"{JOINT_NAMES[worst]} tracking error "
                f"{errors[worst]:.3f}rad is too large"
            )
    for joint, tau0 in zip(WAIST_JOINTS, baseline_tau):
        tau = state.upper_tau[joint - 12]
        if (
            abs(tau) > MAX_WAIST_TORQUE_NM[joint]
            or abs(tau - tau0) > MAX_WAIST_TORQUE_RISE_NM[joint]
        ):
            raise RuntimeError(
                f"{JOINT_NAMES[joint]} torque guard triggered: "
                f"tau={tau:+.2f}Nm, baseline={tau0:+.2f}Nm"
            )


def send_path(
    path: Iterable[tuple[float, ...]],
    *,
    publisher: Any,
    message: Any,
    crc: Any,
    monitor: LowStateMonitor,
    baseline_mode_machine: int,
    baseline_tau: tuple[float, float, float],
    stop_event: threading.Event,
    weight: float = 1.0,
) -> tuple[float, ...]:
    next_tick = time.monotonic()
    last: tuple[float, ...] | None = None
    for target in path:
        if stop_event.is_set():
            raise KeyboardInterrupt
        state = require_fresh_state(monitor, baseline_mode_machine)
        guard_tracking(state, target, baseline_tau, weight)
        write_command(publisher, message, crc, target, weight)
        last = target
        next_tick += CONTROL_DT
        delay = next_tick - time.monotonic()
        if delay < -MAX_LOOP_LAG_S:
            raise RuntimeError(f"control loop missed its deadline by {-delay:.3f}s")
        if delay > 0.0:
            time.sleep(delay)
    if last is None:
        raise ValueError("cannot send an empty path")
    return last


def acquire_ownership(
    baseline: tuple[float, ...],
    *,
    publisher: Any,
    message: Any,
    crc: Any,
    monitor: LowStateMonitor,
    baseline_mode_machine: int,
    baseline_tau: tuple[float, float, float],
    stop_event: threading.Event,
    duration: float = ACQUIRE_SECONDS,
) -> None:
    """Acquire slot-29 ownership with Unitree's documented squared ramp.

    Every packet keeps slots 12..28 at the same freshly captured baseline.
    Feedback speed, mode, tracking, torque, and timing guards remain active
    during the entire transition.  This function deliberately performs no
    target motion and never relaxes the 0.15-rad/s waist-speed stop.
    """

    baseline = validate_upper_pose(baseline, waist_margin=True)
    if not math.isfinite(duration) or not 2.0 <= duration <= 5.0:
        raise ValueError("ownership acquisition duration must be within [2, 5] seconds")
    steps = max(2, math.ceil(duration * CONTROL_HZ))
    start = time.monotonic()
    for step in range(steps + 1):
        if stop_event.is_set():
            raise KeyboardInterrupt
        scheduled = start + step * duration / steps
        delay = scheduled - time.monotonic()
        if delay < -MAX_LOOP_LAG_S:
            raise RuntimeError(
                f"ownership-acquire loop missed its deadline by {-delay:.3f}s"
            )
        if delay > 0.0:
            time.sleep(delay)

        state = require_fresh_state(monitor, baseline_mode_machine)
        ratio = step / steps
        weight = ratio * ratio
        # Keep the tracking guard fully active even while the blend weight is
        # below 0.5.  Slow drift during acquisition must abort rather than be
        # converted into a later position correction as ownership rises.
        guard_tracking(state, baseline, baseline_tau, 1.0)
        write_command(publisher, message, crc, baseline, weight)


def hold_target(
    target: tuple[float, ...],
    duration: float,
    *,
    publisher: Any,
    message: Any,
    crc: Any,
    monitor: LowStateMonitor,
    baseline_mode_machine: int,
    baseline_tau: tuple[float, float, float],
    stop_event: threading.Event,
) -> None:
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("hold duration must be finite and non-negative")
    deadline = time.monotonic() + duration
    next_tick = time.monotonic()
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise KeyboardInterrupt
        state = require_fresh_state(monitor, baseline_mode_machine)
        guard_tracking(state, target, baseline_tau, 1.0)
        write_command(publisher, message, crc, target, 1.0)
        next_tick += CONTROL_DT
        delay = next_tick - time.monotonic()
        if delay < -MAX_LOOP_LAG_S:
            raise RuntimeError(f"hold loop missed its deadline by {-delay:.3f}s")
        if delay > 0.0:
            time.sleep(delay)


def wait_at_baseline(
    baseline: tuple[float, ...],
    *,
    publisher: Any,
    message: Any,
    crc: Any,
    monitor: LowStateMonitor,
    baseline_mode_machine: int,
    baseline_tau: tuple[float, float, float],
    stop_event: threading.Event,
    stable_seconds: float = HOLD_SECONDS,
    timeout: float = 2.0,
) -> None:
    """Hold baseline until all waist axes track it continuously."""

    deadline = time.monotonic() + timeout
    next_tick = time.monotonic()
    stable_since: float | None = None
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise KeyboardInterrupt
        state = require_fresh_state(monitor, baseline_mode_machine)
        guard_tracking(state, baseline, baseline_tau, 1.0)
        write_command(publisher, message, crc, baseline, 1.0)
        error = max(
            abs(state.upper_q[joint - 12] - baseline[joint - 12])
            for joint in WAIST_JOINTS
        )
        now = time.monotonic()
        if error <= FINAL_TRACKING_TOLERANCE_RAD:
            if stable_since is None:
                stable_since = now
            elif now - stable_since >= stable_seconds:
                return
        else:
            stable_since = None
        next_tick += CONTROL_DT
        delay = next_tick - time.monotonic()
        if delay < -MAX_LOOP_LAG_S:
            raise RuntimeError(
                f"baseline-settle loop missed its deadline by {-delay:.3f}s"
            )
        if delay > 0.0:
            time.sleep(delay)
    raise RuntimeError("waist did not settle at the captured baseline before release")


def fade_ownership(
    publisher: Any,
    message: Any,
    crc: Any,
    baseline: tuple[float, ...],
    monitor: LowStateMonitor,
    baseline_mode_machine: int,
    baseline_tau: tuple[float, float, float],
    stop_event: threading.Event,
    *,
    duration: float = RELEASE_SECONDS,
) -> None:
    """Normal-only release: hold baseline while smoothly fading weight to zero."""

    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("release duration must be finite and positive")
    start = time.monotonic()
    next_tick = start
    while time.monotonic() - start < duration:
        if stop_event.is_set():
            raise KeyboardInterrupt
        state = require_fresh_state(monitor, baseline_mode_machine)
        elapsed = time.monotonic() - start
        weight = 1.0 - smoothstep(elapsed / duration)
        guard_tracking(state, baseline, baseline_tau, weight)
        write_command(publisher, message, crc, baseline, weight)
        next_tick += CONTROL_DT
        delay = next_tick - time.monotonic()
        if delay < -MAX_LOOP_LAG_S:
            raise RuntimeError(f"release loop missed its deadline by {-delay:.3f}s")
        if delay > 0.0:
            time.sleep(delay)
    write_command(publisher, message, crc, baseline, 0.0)


def emergency_release(
    publisher: Any,
    message: Any,
    crc: Any,
    last_command: tuple[float, ...],
) -> None:
    """Fault release: exactly one best-effort weight-zero command, no recovery."""

    write_command(publisher, message, crc, last_command, 0.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eno2", help="robot-facing interface")
    parser.add_argument(
        "--sdk-root",
        default=str(DEFAULT_SDK_ROOT),
        help="clean official unitree_sdk2_python checkout",
    )
    parser.add_argument(
        "--ownership-smoke-test",
        action="store_true",
        help="acquire/hold/release arm_sdk at the live pose; skip every waist target phase",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="permit the fixed hardware calibration after typed confirmation",
    )
    return parser.parse_args(argv)


def print_plan(args: argparse.Namespace) -> None:
    nominal = (0.0,) * len(UPPER_BODY_JOINTS)
    phases = build_calibration_phases(nominal)
    print("G1 waist calibration (all targets relative to one fresh live pose):")
    if args.ownership_smoke_test:
        print("  trajectory: OWNERSHIP-ONLY smoke test; all waist target phases skipped")
    else:
        for joint in WAIST_JOINTS:
            delta_deg = math.degrees(AXIS_DELTA_RAD[joint])
            duration = next(
                phase.duration
                for phase in phases
                if phase.joint == joint and phase.label.endswith("positive")
            )
            print(
                f"  {joint:2d} {JOINT_NAMES[joint]:12s}: +{delta_deg:.1f} deg -> "
                f"baseline -> -{delta_deg:.1f} deg -> baseline "
                f"({duration:.1f}s/leg, {HOLD_SECONDS:.1f}s holds)"
            )
    print(f"  required controller: FSM {REQUIRED_FSM}, fsm_mode 0, owner ai")
    print(
        f"  limits: <= {MAX_COMMAND_SPEED_RAD_S:.2f}rad/s, "
        f"<= {MAX_COMMAND_STEP_RAD:.3f}rad per {CONTROL_DT:.2f}s tick"
    )
    print(f"  ownership handoff: {ACQUIRE_SECONDS:.1f}s squared weight ramp at live pose")
    print("  command layout: upper body 12..28 + weight 29; legs 0..11 untouched")
    print(f"  SDK source: {Path(args.sdk_root).expanduser()}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print_plan(args)
    if not args.execute:
        print("[DRY RUN] No SDK import, DDS initialization, RPC call, or robot command occurred.")
        return 0

    publisher = message = crc = None
    low_subscriber = arm_subscriber = None
    robot_state_client = None
    service_was_stopped = False
    baseline: RobotState | None = None
    initial_upper_q: tuple[float, ...] | None = None
    baseline_tau: tuple[float, float, float] | None = None
    last_command: tuple[float, ...] | None = None
    acquired_weight = False
    motion_returned = False
    emergency_abort = False
    monitor = LowStateMonitor()
    stop_event = threading.Event()
    old_handlers: dict[int, Any] = {}
    return_code = 3

    try:
        validate_interface(args.interface)
        sdk_root = resolve_sdk_root(args.sdk_root)
        sdk = load_official_sdk(sdk_root)
        print(f"Verified SDK import: {sdk['origin']}")

        sdk["ChannelFactoryInitialize"](0, args.interface)
        low_subscriber = sdk["ChannelSubscriber"](LOWSTATE_TOPIC, sdk["LowState"])
        low_subscriber.Init(monitor.handle, 10)
        observer = ArmCommandObserver()
        arm_subscriber = sdk["ChannelSubscriber"](ARM_TOPIC, sdk["LowCmd"])
        arm_subscriber.Init(observer.handle, 10)

        switcher = sdk["MotionSwitcherClient"]()
        switcher.SetTimeout(3.0)
        switcher.Init()
        loco = sdk["LocoClient"]()
        loco.SetTimeout(3.0)
        loco.Init()
        robot_state_client = sdk["RobotStateClient"]()
        robot_state_client.SetTimeout(3.0)
        robot_state_client.Init()

        fsm, fsm_mode = verify_factory_context(switcher, loco)
        baseline = monitor.wait(5.0)
        initial_upper_q = validate_upper_pose(baseline.upper_q, waist_margin=True)
        if max(abs(value) for value in baseline.upper_dq) > 0.20:
            raise RuntimeError("upper body is moving too quickly for waist calibration")
        build_calibration_phases(initial_upper_q)

        service_status = require_factory_arm_service_status(robot_state_client)
        if service_status == arm_base.SERVICE_RUNNING:
            print(f"Factory {ARM_ACTION_SERVICE} will be stopped only after confirmation.")
        else:
            observer.reset()
            time.sleep(COMPETING_STREAM_OBSERVE_SECONDS)
            if observer.packets:
                raise RuntimeError(
                    f"another {ARM_TOPIC} publisher is active "
                    f"({observer.packets} packets observed)"
                )

        verify_factory_context(switcher, loco)
        latest = require_fresh_state(monitor, baseline.mode_machine)
        pose_change = max(abs(a - b) for a, b in zip(latest.upper_q, initial_upper_q))
        if pose_change > math.radians(1.0):
            raise RuntimeError("upper-body pose changed during preflight; rerun when static")

        print(f"Preflight passed: FSM {fsm}, fsm_mode {fsm_mode}, factory ownership ai.")
        print("Clear the torso sweep volume and keep the physical remote/e-stop in hand.")
        if input(f"Type {CONFIRMATION} to execute: ") != CONFIRMATION:
            print("[CANCELLED] No arm_sdk publisher was created.")
            return 5

        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda *_args: stop_event.set())
        if stop_event.is_set():
            raise KeyboardInterrupt

        current_service_status = require_factory_arm_service_status(robot_state_client)
        if current_service_status == arm_base.SERVICE_RUNNING:
            print(f"Stopping factory {ARM_ACTION_SERVICE} before taking arm_sdk ownership.")
            # Set this before the RPC so a successful stop with a lost reply is
            # still paired with a restoration attempt in finally.
            service_was_stopped = True
            set_factory_arm_service(robot_state_client, False)

        observer.reset()
        time.sleep(COMPETING_STREAM_OBSERVE_SECONDS)
        if stop_event.is_set():
            raise KeyboardInterrupt
        if observer.packets:
            raise RuntimeError(
                f"another {ARM_TOPIC} publisher is active ({observer.packets} packets observed)"
            )

        verify_factory_context(switcher, loco)
        latest = wait_for_upper_body_settle(monitor, baseline.mode_machine)
        baseline = latest
        initial_upper_q = validate_upper_pose(latest.upper_q, waist_margin=True)
        baseline_tau = tuple(latest.upper_tau[joint - 12] for joint in WAIST_JOINTS)
        phases = build_calibration_phases(initial_upper_q)
        print("Factory arm service stopped; fresh upper-body baseline captured.")

        publisher = sdk["ChannelPublisher"](ARM_TOPIC, sdk["LowCmd"])
        publisher.Init()
        message = sdk["make_low_cmd"]()
        crc = sdk["CRC"]()

        # Recapture once more immediately before the first ownership packet.
        latest = require_fresh_state(monitor, baseline.mode_machine)
        initial_upper_q = validate_upper_pose(latest.upper_q, waist_margin=True)
        baseline_tau = tuple(latest.upper_tau[joint - 12] for joint in WAIST_JOINTS)
        phases = build_calibration_phases(initial_upper_q)
        last_command = initial_upper_q
        # Mark cleanup as required before the first ramp packet.  If a speed,
        # torque, tracking, or timing guard aborts partway through acquisition,
        # finally must still send an immediate weight-zero packet.
        acquired_weight = True
        acquire_ownership(
            initial_upper_q,
            publisher=publisher,
            message=message,
            crc=crc,
            monitor=monitor,
            baseline_mode_machine=baseline.mode_machine,
            baseline_tau=baseline_tau,
            stop_event=stop_event,
        )

        hold_target(
            initial_upper_q,
            OWNERSHIP_HOLD_SECONDS,
            publisher=publisher,
            message=message,
            crc=crc,
            monitor=monitor,
            baseline_mode_machine=baseline.mode_machine,
            baseline_tau=baseline_tau,
            stop_event=stop_event,
        )

        if args.ownership_smoke_test:
            verify_factory_context(switcher, loco)
            wait_at_baseline(
                initial_upper_q,
                publisher=publisher,
                message=message,
                crc=crc,
                monitor=monitor,
                baseline_mode_machine=baseline.mode_machine,
                baseline_tau=baseline_tau,
                stop_event=stop_event,
            )
            last_command = initial_upper_q
            motion_returned = True
            print(
                "[SMOKE COMPLETE] Ownership ramp and same-pose hold passed; "
                "no waist target phase was sent."
            )
        else:
            for phase in phases:
                verify_factory_context(switcher, loco)
                print(
                    f"[PHASE] {phase.label}: {phase.duration:.1f}s + "
                    f"{phase.hold_seconds:.1f}s hold"
                )
                last_command = send_path(
                    phase.path,
                    publisher=publisher,
                    message=message,
                    crc=crc,
                    monitor=monitor,
                    baseline_mode_machine=baseline.mode_machine,
                    baseline_tau=baseline_tau,
                    stop_event=stop_event,
                )
                hold_target(
                    phase.target_upper_q,
                    phase.hold_seconds,
                    publisher=publisher,
                    message=message,
                    crc=crc,
                    monitor=monitor,
                    baseline_mode_machine=baseline.mode_machine,
                    baseline_tau=baseline_tau,
                    stop_event=stop_event,
                )

            verify_factory_context(switcher, loco)
            wait_at_baseline(
                initial_upper_q,
                publisher=publisher,
                message=message,
                crc=crc,
                monitor=monitor,
                baseline_mode_machine=baseline.mode_machine,
                baseline_tau=baseline_tau,
                stop_event=stop_event,
            )
            last_command = initial_upper_q
            motion_returned = True
            print("[MOTION COMPLETE] Waist sequence returned to the captured baseline.")
        return_code = 0
    except KeyboardInterrupt:
        print("[INTERRUPTED] Immediate arm_sdk ownership release; no recovery trajectory.")
        emergency_abort = True
        return_code = 130
    except Exception as error:
        print(f"[ABORTED] {error}")
        emergency_abort = True
        return_code = 3
    finally:
        try:
            if (
                acquired_weight
                and publisher is not None
                and message is not None
                and crc is not None
                and last_command is not None
            ):
                if (
                    motion_returned
                    and not emergency_abort
                    and initial_upper_q is not None
                    and baseline is not None
                    and baseline_tau is not None
                ):
                    try:
                        fade_ownership(
                            publisher,
                            message,
                            crc,
                            initial_upper_q,
                            monitor,
                            baseline.mode_machine,
                            baseline_tau,
                            stop_event,
                        )
                        print("arm_sdk ownership faded to zero at the captured baseline.")
                    except BaseException as release_error:
                        print(f"[RELEASE STOP] {release_error}; sending immediate weight zero.")
                        return_code = 3 if return_code == 0 else return_code
                        try:
                            emergency_release(publisher, message, crc, last_command)
                        except Exception as zero_error:
                            print(f"[RELEASE WARNING] Final weight-zero write failed: {zero_error}")
                else:
                    try:
                        emergency_release(publisher, message, crc, last_command)
                        print("[EMERGENCY RELEASE] Sent one weight-zero arm_sdk packet.")
                    except Exception as release_error:
                        print(f"[RELEASE WARNING] Final weight-zero write failed: {release_error}")
            acquired_weight = False
        finally:
            if publisher is not None:
                try:
                    publisher.Close()
                    print(
                        "arm_sdk publisher closed; leg command slots 0..11 were never written."
                    )
                except Exception as close_error:
                    print(f"[CLOSE WARNING] arm_sdk publisher close failed: {close_error}")
                    return_code = 3

        if service_was_stopped and robot_state_client is not None:
            try:
                print(f"Restoring factory {ARM_ACTION_SERVICE} service.")
                set_factory_arm_service(robot_state_client, True)
                print(f"Factory {ARM_ACTION_SERVICE} service restored.")
            except Exception as restore_error:
                print(f"[CRITICAL] Factory arm service restoration failed: {restore_error}")
                return_code = 3
        for subscriber in (arm_subscriber, low_subscriber):
            if subscriber is not None:
                subscriber.Close()
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
