#!/usr/bin/env python3
"""Dry-run-first, guarded left-arm lift for a Unitree G1 29-DoF robot.

This tool uses Unitree's high-level ``rt/arm_sdk`` overlay.  It never writes
the leg command slots, and it does not release the factory locomotion mode.
Without ``--execute`` it only validates and prints the planned relative pose.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ARM_TOPIC = "rt/arm_sdk"
LOWSTATE_TOPIC = "rt/lowstate"
ARM_ACTION_SERVICE = "g1_arm_example"
DEFAULT_SDK_ROOT = Path.home() / "unitree_sdk2_python"
DISALLOWED_NESTED_SDK = Path(__file__).resolve().parent / "unitree_sdk2_python"

# Official G1 29-DoF layout.  arm_sdk owns the 3 waist and 14 arm positions;
# slot 29 carries the ownership weight.  Slots 0..11 remain factory-owned.
UPPER_BODY_JOINTS = tuple(range(12, 29))
WEIGHT_SLOT = 29
LEFT_SHOULDER_PITCH = 15
LEFT_SHOULDER_ROLL = 16
LEFT_ELBOW = 18
SELECTED_JOINTS = (LEFT_SHOULDER_PITCH, LEFT_SHOULDER_ROLL, LEFT_ELBOW)

JOINT_NAMES = {
    12: "waist_yaw",
    13: "waist_roll",
    14: "waist_pitch",
    15: "left_shoulder_pitch",
    16: "left_shoulder_roll",
    17: "left_shoulder_yaw",
    18: "left_elbow",
    19: "left_wrist_roll",
    20: "left_wrist_pitch",
    21: "left_wrist_yaw",
    22: "right_shoulder_pitch",
    23: "right_shoulder_roll",
    24: "right_shoulder_yaw",
    25: "right_elbow",
    26: "right_wrist_roll",
    27: "right_wrist_pitch",
    28: "right_wrist_yaw",
}

# Limits from the local G1 29-DoF model.  The selected target receives an
# extra margin so this small probe cannot deliberately approach a hard stop.
JOINT_LIMITS_RAD = {
    12: (-2.618, 2.618),
    13: (-0.52, 0.52),
    14: (-0.52, 0.52),
    15: (-3.0892, 2.6704),
    16: (-1.5882, 2.2515),
    17: (-2.618, 2.618),
    18: (-1.0472, 2.0944),
    19: (-1.97222, 1.97222),
    20: (-1.61443, 1.61443),
    21: (-1.61443, 1.61443),
    22: (-3.0892, 2.6704),
    23: (-2.2515, 1.5882),
    24: (-2.618, 2.618),
    25: (-1.0472, 2.0944),
    26: (-1.97222, 1.97222),
    27: (-1.61443, 1.61443),
    28: (-1.61443, 1.61443),
}

COMPATIBLE_FACTORY_FSMS = frozenset({4, 500, 501, 801, 802})
GET_FSM_MODE_API_ID = 7002
SERVICE_SWITCH_API_ID = 1001
SERVICE_RUNNING = 0
SERVICE_STOPPED = 1

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
MAX_COMMAND_SPEED_RAD_S = 0.12
MAX_COMMAND_STEP_RAD = MAX_COMMAND_SPEED_RAD_S * CONTROL_DT
MAX_LOOP_LAG_S = 0.10
MAX_FEEDBACK_AGE_S = 0.12
MAX_OBSERVED_SELECTED_SPEED_RAD_S = 0.30
MAX_TRACKING_ERROR_RAD = math.radians(9.0)
MAX_SELECTED_TORQUE_NM = 12.0
MAX_SELECTED_TORQUE_RISE_NM = 6.0
TARGET_LIMIT_MARGIN_RAD = 0.08
FEEDBACK_LIMIT_TOLERANCE_RAD = 0.05
OWNERSHIP_HOLD_SECONDS = 1.0
RELEASE_SECONDS = 5.0
RECOVERY_SECONDS = 2.5
COMPETING_STREAM_OBSERVE_SECONDS = 1.0
MAX_DELTA_DEG = 15.0
CONFIRMATION = "MOVE LEFT ARM WITH ARM SDK"


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def smoothstep(value: float) -> float:
    value = clamp01(value)
    return value * value * (3.0 - 2.0 * value)


def validate_interface(name: str) -> str:
    if not name or name not in {entry[1] for entry in socket.if_nameindex()}:
        raise ValueError(f"network interface does not exist: {name!r}")
    return name


def resolve_sdk_root(value: str | os.PathLike[str]) -> Path:
    root = Path(value).expanduser().resolve()
    if root == DISALLOWED_NESTED_SDK.resolve():
        raise ValueError(
            "the bundled unitree_g1_vibes/unitree_sdk2_python checkout is an older "
            "patched copy; use /home/jykd/unitree_sdk2_python"
        )
    if not (root / "unitree_sdk2py" / "__init__.py").is_file():
        raise ValueError(f"not a unitree_sdk2_python source root: {root}")
    return root


def path_is_within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath((str(path.resolve()), str(root.resolve()))) == str(root.resolve())
    except ValueError:
        return False


def verify_sdk_origin(module_file: str | os.PathLike[str], sdk_root: Path) -> Path:
    origin = Path(module_file).resolve()
    if not path_is_within(origin, sdk_root):
        raise RuntimeError(f"unitree_sdk2py loaded from {origin}, expected beneath {sdk_root}")
    return origin


def load_official_sdk(sdk_root: Path) -> dict[str, Any]:
    """Load SDK symbols only after execution was explicitly requested."""
    root_text = str(sdk_root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    already_loaded = sys.modules.get("unitree_sdk2py")
    if already_loaded is not None:
        verify_sdk_origin(getattr(already_loaded, "__file__", ""), sdk_root)
    package = importlib.import_module("unitree_sdk2py")
    origin = verify_sdk_origin(package.__file__, sdk_root)

    channel = importlib.import_module("unitree_sdk2py.core.channel")
    switcher_module = importlib.import_module(
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client"
    )
    loco_module = importlib.import_module("unitree_sdk2py.g1.loco.g1_loco_client")
    state_client_module = importlib.import_module(
        "unitree_sdk2py.go2.robot_state.robot_state_client"
    )
    defaults = importlib.import_module("unitree_sdk2py.idl.default")
    hg_idl = importlib.import_module("unitree_sdk2py.idl.unitree_hg.msg.dds_")
    crc_module = importlib.import_module("unitree_sdk2py.utils.crc")
    return {
        "origin": origin,
        "ChannelFactoryInitialize": channel.ChannelFactoryInitialize,
        "ChannelPublisher": channel.ChannelPublisher,
        "ChannelSubscriber": channel.ChannelSubscriber,
        "MotionSwitcherClient": switcher_module.MotionSwitcherClient,
        "LocoClient": loco_module.LocoClient,
        "RobotStateClient": state_client_module.RobotStateClient,
        "make_low_cmd": defaults.unitree_hg_msg_dds__LowCmd_,
        "LowCmd": hg_idl.LowCmd_,
        "LowState": hg_idl.LowState_,
        "CRC": crc_module.CRC,
    }


def validate_delta_degrees(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or abs(value) > MAX_DELTA_DEG:
        raise ValueError(f"{name} must be finite and within +/-{MAX_DELTA_DEG:g} degrees")
    return value


def make_delta_map(
    shoulder_pitch_deg: float, shoulder_roll_deg: float, elbow_deg: float
) -> dict[int, float]:
    values = {
        LEFT_SHOULDER_PITCH: validate_delta_degrees(shoulder_pitch_deg, "shoulder-pitch-deg"),
        LEFT_SHOULDER_ROLL: validate_delta_degrees(shoulder_roll_deg, "shoulder-roll-deg"),
        LEFT_ELBOW: validate_delta_degrees(elbow_deg, "elbow-deg"),
    }
    if not any(abs(value) > 1e-9 for value in values.values()):
        raise ValueError("at least one left-arm delta must be non-zero")
    return {joint: math.radians(value) for joint, value in values.items()}


def validate_upper_pose(
    values: Iterable[float], *, selected_margin: bool = False
) -> tuple[float, ...]:
    pose = tuple(float(value) for value in values)
    if len(pose) != len(UPPER_BODY_JOINTS) or not all(math.isfinite(value) for value in pose):
        raise ValueError("upper-body pose must contain 17 finite values")
    for local, joint in enumerate(UPPER_BODY_JOINTS):
        lower, upper = JOINT_LIMITS_RAD[joint]
        margin = TARGET_LIMIT_MARGIN_RAD if selected_margin and joint in SELECTED_JOINTS else 0.0
        if not lower + margin <= pose[local] <= upper - margin:
            raise ValueError(
                f"{JOINT_NAMES[joint]} target {pose[local]:+.4f}rad is outside "
                f"the allowed [{lower + margin:+.4f}, {upper - margin:+.4f}]rad"
            )
    return pose


def build_lift_target(
    initial_upper_q: Iterable[float], delta_by_joint_rad: dict[int, float]
) -> tuple[float, ...]:
    initial = validate_upper_pose(initial_upper_q)
    if set(delta_by_joint_rad) != set(SELECTED_JOINTS):
        raise ValueError("the lift target must define exactly shoulder pitch/roll and elbow")
    target = list(initial)
    for joint, delta in delta_by_joint_rad.items():
        if not math.isfinite(delta):
            raise ValueError("joint delta contains a non-finite value")
        target[joint - UPPER_BODY_JOINTS[0]] += delta
    return validate_upper_pose(target, selected_margin=True)


def automatic_duration(
    initial: Iterable[float], target: Iterable[float], *, target_margin: bool = True
) -> float:
    initial_pose = validate_upper_pose(initial)
    target_pose = validate_upper_pose(target, selected_margin=target_margin)
    peak_delta = max(abs(a - b) for a, b in zip(initial_pose, target_pose))
    # Cubic smoothstep has a peak derivative 1.5 times its mean derivative.
    return max(3.0, math.ceil(1.5 * peak_delta / MAX_COMMAND_SPEED_RAD_S * 10.0) / 10.0)


def smooth_path(
    initial: Iterable[float],
    target: Iterable[float],
    duration: float,
    *,
    target_margin: bool = True,
) -> list[tuple[float, ...]]:
    start = validate_upper_pose(initial)
    goal = validate_upper_pose(target, selected_margin=target_margin)
    if not math.isfinite(duration) or not 2.0 <= duration <= 8.0:
        raise ValueError("duration must be finite and within [2, 8] seconds")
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
    return result


@dataclass(frozen=True)
class RobotState:
    upper_q: tuple[float, ...]
    upper_dq: tuple[float, ...]
    upper_tau: tuple[float, ...]
    all_q: tuple[float, ...]
    all_dq: tuple[float, ...]
    mode_machine: int
    timestamp: float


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
    enforce_selected_speed: bool = True,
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
    selected_speeds = {
        joint: abs(state.upper_dq[joint - 12]) for joint in SELECTED_JOINTS
    }
    fastest_joint = max(selected_speeds, key=selected_speeds.get)
    fastest_speed = selected_speeds[fastest_joint]
    if enforce_selected_speed and fastest_speed > MAX_OBSERVED_SELECTED_SPEED_RAD_S:
        raise RuntimeError(
            f"{JOINT_NAMES[fastest_joint]} feedback speed is too high: "
            f"{fastest_speed:.3f}rad/s"
        )
    return state


def wait_for_upper_body_settle(
    monitor: LowStateMonitor,
    expected_mode_machine: int,
    *,
    stable_seconds: float = 0.5,
    timeout: float = 4.0,
) -> RobotState:
    """Require a continuous slow interval, then return the newest live pose."""
    deadline = time.monotonic() + timeout
    stable_since: float | None = None
    latest: RobotState | None = None
    while time.monotonic() < deadline:
        latest = require_fresh_state(
            monitor,
            expected_mode_machine,
            enforce_selected_speed=False,
        )
        now = time.monotonic()
        if max(abs(value) for value in latest.upper_dq) <= 0.25:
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


@dataclass
class ArmCommandObserver:
    packets: int = 0

    def handle(self, _message: Any) -> None:
        self.packets += 1

    def reset(self) -> None:
        self.packets = 0


def configure_message(
    message: Any, target_upper_q: Iterable[float], weight: float
) -> None:
    target = validate_upper_pose(target_upper_q)
    for local, joint in enumerate(UPPER_BODY_JOINTS):
        command = message.motor_cmd[joint]
        # Do not apply raw rt/lowcmd fields here. Unitree's official
        # rt/arm_sdk example leaves both LowCmd.mode_machine and MotorCmd.mode
        # at their generated defaults and uses slot 29 as the overlay
        # ownership mechanism.
        command.q = target[local]
        command.dq = 0.0
        command.tau = 0.0
        command.kp = 60.0
        command.kd = 1.5
    message.motor_cmd[WEIGHT_SLOT].q = clamp01(weight)


def get_fsm_mode(client: Any) -> tuple[int, int | None]:
    getter = getattr(client, "GetFsmMode", None)
    if callable(getter):
        code, mode = getter()
        return int(code), None if mode is None else int(mode)
    call = getattr(client, "_Call", None)
    if not callable(call):
        raise RuntimeError("LocoClient does not expose GetFsmMode or the registered RPC call")
    code, data = call(GET_FSM_MODE_API_ID, json.dumps({}))
    if int(code) != 0:
        return int(code), None
    try:
        return 0, int(json.loads(data)["data"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid GetFsmMode response: {data!r}") from error


def verify_factory_fsm(client: Any, required_fsm: int | None = None) -> tuple[int, int]:
    code, value = client.GetFsmId()
    if int(code) != 0 or value is None:
        raise RuntimeError(f"GetFsmId failed: code={code}, value={value}")
    fsm = int(value)
    if fsm not in COMPATIBLE_FACTORY_FSMS:
        raise RuntimeError(
            f"FSM {fsm} is not a supported factory arm-overlay state; expected one of "
            f"{sorted(COMPATIBLE_FACTORY_FSMS)}"
        )
    if required_fsm is not None and fsm != int(required_fsm):
        raise RuntimeError(f"FSM {required_fsm} was explicitly required, but current FSM is {fsm}")
    mode_code, fsm_mode = get_fsm_mode(client)
    if mode_code != 0 or fsm_mode != 0:
        raise RuntimeError(
            f"a static factory controller (fsm_mode 0) is required; "
            f"code={mode_code}, fsm_mode={fsm_mode}"
        )
    return fsm, int(fsm_mode)


def check_ai_ownership(switcher: Any) -> None:
    code, data = switcher.CheckMode()
    name = data.get("name") if isinstance(data, dict) else None
    if int(code) != 0 or name != "ai":
        raise RuntimeError(f"factory ai motion ownership is required; code={code}, mode={name!r}")


def find_service_status(client: Any, name: str = ARM_ACTION_SERVICE) -> int | None:
    code, services = client.ServiceList()
    if int(code) != 0 or services is None:
        raise RuntimeError(f"ServiceList failed with code {code}")
    for service in services:
        if service.name == name:
            status = int(service.status)
            if status not in {SERVICE_RUNNING, SERVICE_STOPPED}:
                raise RuntimeError(f"unexpected {name} status {status}")
            return status
    return None


def set_factory_arm_service(
    client: Any, enabled: bool, timeout: float = 8.0, poll_interval: float = 0.1
) -> None:
    """Switch and confirm the factory arm service.

    Unitree's current C++ example checks the status returned directly by
    ``ServiceSwitch``.  The Python wrapper discards that status, and this G1's
    ``ServiceList`` remains stale during the transition.  Read the registered
    RPC response directly when available, with a wrapper/List fallback for
    SDK variants that do not expose ``_Call``.
    """
    expected = SERVICE_RUNNING if enabled else SERVICE_STOPPED
    action = "start" if enabled else "stop"
    deadline = time.monotonic() + timeout
    last_status: int | None = None
    while time.monotonic() < deadline:
        raw_call = getattr(client, "_Call", None)
        if callable(raw_call):
            code, data = raw_call(
                SERVICE_SWITCH_API_ID,
                json.dumps(
                    {"name": ARM_ACTION_SERVICE, "switch": int(bool(enabled))}
                ),
            )
            if int(code) != 0:
                raise RuntimeError(
                    f"failed to {action} {ARM_ACTION_SERVICE}: code={code}"
                )
            try:
                last_status = int(json.loads(data)["status"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"invalid {ARM_ACTION_SERVICE} switch response: {data!r}"
                ) from error
        else:
            code = client.ServiceSwitch(ARM_ACTION_SERVICE, bool(enabled))
            if int(code) != 0:
                raise RuntimeError(
                    f"failed to {action} {ARM_ACTION_SERVICE}: code={code}"
                )
            last_status = find_service_status(client)
        if last_status == expected:
            return
        time.sleep(poll_interval)
    raise RuntimeError(
        f"{ARM_ACTION_SERVICE} did not {action} within {timeout:.1f}s; "
        f"last status={last_status}"
    )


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
    initial_tau: tuple[float, ...],
    weight: float,
) -> None:
    if weight >= 0.5:
        error = max(
            abs(state.upper_q[joint - 12] - commanded[joint - 12])
            for joint in SELECTED_JOINTS
        )
        if error > MAX_TRACKING_ERROR_RAD:
            raise RuntimeError(f"left-arm tracking error {error:.3f}rad is too large")
    for joint, tau0 in zip(SELECTED_JOINTS, initial_tau):
        tau = state.upper_tau[joint - 12]
        if abs(tau) > MAX_SELECTED_TORQUE_NM or abs(tau - tau0) > MAX_SELECTED_TORQUE_RISE_NM:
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
    initial_tau: tuple[float, ...],
    stop_event: threading.Event,
    weight: float,
) -> tuple[float, ...]:
    next_tick = time.monotonic()
    last: tuple[float, ...] | None = None
    for target in path:
        if stop_event.is_set():
            raise KeyboardInterrupt
        state = require_fresh_state(monitor, baseline_mode_machine)
        guard_tracking(state, target, initial_tau, weight)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eno2", help="robot-facing interface")
    parser.add_argument(
        "--sdk-root",
        default=str(DEFAULT_SDK_ROOT),
        help="clean official unitree_sdk2_python checkout",
    )
    parser.add_argument("--shoulder-pitch-deg", type=float, default=-5.0)
    parser.add_argument("--shoulder-roll-deg", type=float, default=10.0)
    parser.add_argument("--elbow-deg", type=float, default=8.0)
    parser.add_argument("--duration", type=float, help="one-way duration, 2..8 s")
    parser.add_argument("--hold-seconds", type=float, default=0.5)
    parser.add_argument(
        "--require-fsm",
        type=int,
        choices=sorted(COMPATIBLE_FACTORY_FSMS),
        help="optional exact FSM assertion; by default any compatible current factory FSM is accepted",
    )
    parser.add_argument(
        "--manage-factory-arm-service",
        action="store_true",
        help=f"stop and restore {ARM_ACTION_SERVICE} if it is running",
    )
    parser.add_argument(
        "--ownership-smoke-test",
        action="store_true",
        help="acquire/release arm_sdk at the live pose without a requested joint move",
    )
    parser.add_argument("--execute", action="store_true", help="permit hardware publication")
    return parser.parse_args(argv)


def print_plan(args: argparse.Namespace, duration: float, delta: dict[int, float]) -> None:
    print("G1 left-arm lift (relative to the live pose):")
    for joint in SELECTED_JOINTS:
        print(f"  {joint:2d} {JOINT_NAMES[joint]:20s} {math.degrees(delta[joint]):+6.1f} deg")
    if args.ownership_smoke_test:
        print("  trajectory: ownership acquire/release only; no requested joint displacement")
    else:
        print(f"  trajectory: {duration:.1f}s lift, {args.hold_seconds:.1f}s hold, return, release")
    print("  command layout: upper body 12..28 + arm weight 29; leg slots 0..11 untouched")
    print(f"  SDK source: {Path(args.sdk_root).expanduser()}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        delta = make_delta_map(
            args.shoulder_pitch_deg, args.shoulder_roll_deg, args.elbow_deg
        )
        if not math.isfinite(args.hold_seconds) or not 0.0 <= args.hold_seconds <= 5.0:
            raise ValueError("hold-seconds must be finite and within [0, 5]")
        nominal = (0.0,) * len(UPPER_BODY_JOINTS)
        nominal_target = build_lift_target(nominal, delta)
        duration = automatic_duration(nominal, nominal_target) if args.duration is None else args.duration
        smooth_path(nominal, nominal_target, duration)
    except ValueError as error:
        print(f"[INVALID] {error}")
        return 2

    print_plan(args, duration, delta)
    if not args.execute:
        print("[DRY RUN] No SDK import, DDS initialization, RPC call, or robot command occurred.")
        return 0

    publisher = message = crc = None
    low_subscriber = arm_subscriber = None
    robot_state_client = None
    service_was_stopped = False
    baseline: RobotState | None = None
    initial_upper_q: tuple[float, ...] | None = None
    last_command: tuple[float, ...] | None = None
    # This always tracks the last weight whose DDS write succeeded.  An
    # intended-but-rejected packet must never be treated as acquired ownership
    # during cleanup.
    acquired_weight = 0.0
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
        check_ai_ownership(switcher)
        loco = sdk["LocoClient"]()
        loco.SetTimeout(3.0)
        loco.Init()
        fsm, fsm_mode = verify_factory_fsm(loco, args.require_fsm)
        robot_state_client = sdk["RobotStateClient"]()
        robot_state_client.SetTimeout(3.0)
        robot_state_client.Init()

        baseline = monitor.wait(5.0)
        initial_upper_q = validate_upper_pose(baseline.upper_q)
        if max(abs(value) for value in baseline.upper_dq) > 0.25:
            raise RuntimeError("upper body is moving too quickly to acquire arm_sdk ownership")
        target = build_lift_target(initial_upper_q, delta)
        outward = smooth_path(initial_upper_q, target, duration)
        initial_tau = tuple(baseline.upper_tau[joint - 12] for joint in SELECTED_JOINTS)

        service_status = find_service_status(robot_state_client)
        if service_status == SERVICE_RUNNING and not args.manage_factory_arm_service:
            raise RuntimeError(
                f"factory {ARM_ACTION_SERVICE} is running; use "
                "--manage-factory-arm-service to stop and restore it explicitly"
            )
        if service_status == SERVICE_RUNNING:
            print(f"Factory {ARM_ACTION_SERVICE} will be stopped only after confirmation.")
        else:
            observer.reset()
            time.sleep(COMPETING_STREAM_OBSERVE_SECONDS)
            if observer.packets:
                raise RuntimeError(
                    f"another {ARM_TOPIC} publisher is active "
                    f"({observer.packets} packets observed)"
                )

        check_ai_ownership(switcher)
        verify_factory_fsm(loco, args.require_fsm)
        latest = require_fresh_state(monitor, baseline.mode_machine)
        pose_change = max(abs(a - b) for a, b in zip(latest.upper_q, initial_upper_q))
        if pose_change > math.radians(2.0):
            raise RuntimeError("upper-body pose changed during preflight; rerun from a stable pose")

        print(f"Preflight passed: FSM {fsm}, fsm_mode {fsm_mode}, factory ownership ai.")
        print("Clear the left-arm sweep volume and keep the physical remote/e-stop in hand.")
        if input(f"Type {CONFIRMATION} to execute: ") != CONFIRMATION:
            print("[CANCELLED] No arm publisher was created.")
            return 5

        # Install termination handlers before the first service mutation so a
        # SIGTERM cannot strand the factory arm service in the stopped state.
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda *_args: stop_event.set())
        if stop_event.is_set():
            raise KeyboardInterrupt

        current_service_status = find_service_status(robot_state_client)
        if current_service_status == SERVICE_RUNNING:
            if not args.manage_factory_arm_service:
                raise RuntimeError(f"factory {ARM_ACTION_SERVICE} became active before ownership")
            print(f"Stopping factory {ARM_ACTION_SERVICE} before taking arm ownership.")
            # Mark restoration as required before making the RPC.  If the stop
            # request succeeds but its status acknowledgement times out, the
            # finally block must still attempt to start the factory service.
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

        check_ai_ownership(switcher)
        verify_factory_fsm(loco, args.require_fsm)
        latest = wait_for_upper_body_settle(monitor, baseline.mode_machine)

        # Stopping the factory arm-action service can slightly change the idle
        # arm pose. Re-seed every upper-body target from the post-stop live
        # state so the first weight-zero packet contains no stale position step.
        baseline = latest
        initial_upper_q = validate_upper_pose(latest.upper_q)
        target = build_lift_target(initial_upper_q, delta)
        outward = smooth_path(initial_upper_q, target, duration)
        initial_tau = tuple(
            latest.upper_tau[joint - 12] for joint in SELECTED_JOINTS
        )
        print("Post-stop upper-body pose settled and was recaptured.")

        publisher = sdk["ChannelPublisher"](ARM_TOPIC, sdk["LowCmd"])
        publisher.Init()
        message = sdk["make_low_cmd"]()
        crc = sdk["CRC"]()

        # Current Unitree arm_sdk examples deliberately acquire full ownership
        # in the first packet at a freshly sampled live pose.  A slow 0->1
        # ramp leaves insufficient overlay stiffness after g1_arm_example is
        # stopped and permits a gravity-driven arm transient.
        latest = require_fresh_state(monitor, baseline.mode_machine)
        initial_upper_q = validate_upper_pose(latest.upper_q)
        target = build_lift_target(initial_upper_q, delta)
        outward = smooth_path(initial_upper_q, target, duration)
        initial_tau = tuple(
            latest.upper_tau[joint - 12] for joint in SELECTED_JOINTS
        )
        last_command = initial_upper_q
        write_command(publisher, message, crc, initial_upper_q, 1.0)
        acquired_weight = 1.0

        ownership_start = time.monotonic()
        next_tick = ownership_start
        while time.monotonic() - ownership_start < OWNERSHIP_HOLD_SECONDS:
            if stop_event.is_set():
                raise KeyboardInterrupt
            state = require_fresh_state(monitor, baseline.mode_machine)
            guard_tracking(state, initial_upper_q, initial_tau, 1.0)
            write_command(publisher, message, crc, initial_upper_q, 1.0)
            next_tick += CONTROL_DT
            delay = next_tick - time.monotonic()
            if delay < -MAX_LOOP_LAG_S:
                raise RuntimeError(f"ownership loop missed its deadline by {-delay:.3f}s")
            if delay > 0.0:
                time.sleep(delay)

        if args.ownership_smoke_test:
            motion_returned = True
            print(
                "[SMOKE COMPLETE] arm_sdk ownership held at the live pose; releasing."
            )
        else:
            last_command = send_path(
                outward,
                publisher=publisher,
                message=message,
                crc=crc,
                monitor=monitor,
                baseline_mode_machine=baseline.mode_machine,
                initial_tau=initial_tau,
                stop_event=stop_event,
                weight=1.0,
            )
            hold_deadline = time.monotonic() + args.hold_seconds
            while time.monotonic() < hold_deadline:
                if stop_event.is_set():
                    raise KeyboardInterrupt
                state = require_fresh_state(monitor, baseline.mode_machine)
                guard_tracking(state, target, initial_tau, 1.0)
                write_command(publisher, message, crc, target, 1.0)
                time.sleep(CONTROL_DT)
            last_command = send_path(
                reversed(outward),
                publisher=publisher,
                message=message,
                crc=crc,
                monitor=monitor,
                baseline_mode_machine=baseline.mode_machine,
                initial_tau=initial_tau,
                stop_event=stop_event,
                weight=1.0,
            )
            motion_returned = True
            verify_factory_fsm(loco, args.require_fsm)
            print("[MOTION COMPLETE] Left arm lifted and returned to its initial pose.")
        return_code = 0
    except KeyboardInterrupt:
        print("[INTERRUPTED] Returning toward the initial upper-body pose, then releasing.")
        return_code = 130
    except Exception as error:
        print(f"[ABORTED] {error}")
        emergency_abort = True
        return_code = 3
    finally:
        try:
            if (
                publisher is not None
                and message is not None
                and crc is not None
                and baseline is not None
                and initial_upper_q is not None
            ):
                state = monitor.get()
                if (
                    acquired_weight > 0.0
                    and not motion_returned
                    and not emergency_abort
                    and state is not None
                    and time.monotonic() - state.timestamp <= MAX_FEEDBACK_AGE_S
                    and state.mode_machine == baseline.mode_machine
                ):
                    try:
                        recovery_duration = max(
                            RECOVERY_SECONDS,
                            automatic_duration(
                                state.upper_q, initial_upper_q, target_margin=False
                            ),
                        )
                        recovery_duration = min(recovery_duration, 8.0)
                        recovery = smooth_path(
                            state.upper_q,
                            initial_upper_q,
                            recovery_duration,
                            target_margin=False,
                        )
                        last_command = send_path(
                            recovery,
                            publisher=publisher,
                            message=message,
                            crc=crc,
                            monitor=monitor,
                            baseline_mode_machine=baseline.mode_machine,
                            initial_tau=tuple(
                                baseline.upper_tau[joint - 12] for joint in SELECTED_JOINTS
                            ),
                            stop_event=threading.Event(),
                            weight=acquired_weight,
                        )
                    except Exception as recovery_error:
                        print(f"[RECOVERY STOP] {recovery_error}")

                release_start = time.monotonic()
                while (
                    acquired_weight > 0.0
                    and not emergency_abort
                    and time.monotonic() - release_start < RELEASE_SECONDS
                ):
                    state = monitor.get()
                    if state is None or time.monotonic() - state.timestamp > MAX_FEEDBACK_AGE_S:
                        print("[RELEASE] Feedback became stale; sending a final weight-zero command.")
                        break
                    ratio = (time.monotonic() - release_start) / RELEASE_SECONDS
                    weight = acquired_weight * (1.0 - smoothstep(ratio))
                    follow = state.upper_q
                    try:
                        write_command(
                            publisher, message, crc, follow, weight
                        )
                        last_command = follow
                    except Exception as release_error:
                        print(f"[RELEASE STOP] {release_error}")
                        break
                    time.sleep(CONTROL_DT)
                if last_command is not None:
                    try:
                        write_command(publisher, message, crc, last_command, 0.0)
                        if emergency_abort:
                            print("[EMERGENCY RELEASE] Sent one weight-zero arm_sdk packet.")
                    except Exception as release_error:
                        print(f"[RELEASE WARNING] Final weight-zero write failed: {release_error}")
                acquired_weight = 0.0
        finally:
            if publisher is not None:
                publisher.Close()
                print("Arm publisher closed; leg command slots 0..11 were never written.")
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
