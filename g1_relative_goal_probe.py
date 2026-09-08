#!/usr/bin/env python3
"""Closed-loop, body-relative planar-goal probe for a supervised Unitree G1.

This is deliberately smaller than a navigation controller.  It accepts one
short goal relative to the robot pose observed at startup, subscribes directly
to the normalized FAST-LIO ``/g1/lio/odom`` stream, and commands simultaneous
body-frame ``vx``/``vy`` through the already verified high-level locomotion
RPC.  Yaw is never commanded in this first gate (``omega`` is always zero).

The execute path requires an already active exact FSM 501/fsm_mode 0, physical
attestations, an exact typed token, a cooperative single-owner lock, and a
non-overwriting JSON trace.  It has no mode-transition, arm, waist, low-level
motor, planner, or obstacle-avoidance path.  Loss of feedback or any safety
bound sends a redundant zero-velocity burst; process/link loss is independently
bounded by the 250 ms firmware watchdog attached to every velocity request.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import time
from typing import Any, Callable, Optional

import g1_bounded_planar_probe as planar
import g1_bounded_walk_smoke as walk_safety


ODOM_TOPIC = "/g1/lio/odom"
ODOM_FRAME = "odom_lio"
BASE_FRAME = "base_footprint"
LOCAL_ROS_DOMAIN = "99"
RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"

MAX_GOAL_DISTANCE_M = 0.30
# The factory locomotion service did not enter a gait at 0.10 m/s in two live
# traces; it only produced the normal balance sway.  The repository's
# keyboard controller and the operator's directional checks have already
# established 0.20 m/s as the working forward command.  Keep lateral motion
# beneath the separately verified 0.15 m/s limit.
MAX_SPEED_MPS = 0.20
MAX_ABS_LATERAL_MPS = 0.15
MAX_DURATION_SECONDS = 8.0
GOAL_TOLERANCE_M = 0.07
GOAL_HOLD_SECONDS = 0.50
ODOM_STALE_SECONDS = 0.30
MAX_POSE_JUMP_M = 0.10
MAX_YAW_JUMP_RAD = math.radians(12.0)
GEOFENCE_RADIUS_M = 0.55
MAX_CROSS_TRACK_M = 0.15
MAX_YAW_DRIFT_RAD = math.radians(15.0)
# The verified G1 controller can spend roughly two seconds shifting balance
# before taking its first forward step at 0.10 m/s.  A 1.5-second gate
# therefore classified normal gait initiation as a stall in the first live
# trace.  Three seconds still bounds a true no-motion condition well inside
# the eight-second run while allowing that startup transient to complete.
STALL_WINDOW_SECONDS = 3.00
STALL_REQUIRED_IMPROVEMENT_M = 0.02
MAX_DIVERGENCE_M = 0.08
PROPORTIONAL_GAIN = 2.00
FSM_CHECK_PERIOD_SECONDS = 0.25
INITIAL_ODOM_TIMEOUT_SECONDS = 3.0

COMMAND_HZ = planar.COMMAND_HZ
COMMAND_PERIOD_SECONDS = planar.COMMAND_PERIOD_SECONDS
WATCHDOG_SECONDS = planar.WATCHDOG_SECONDS
REQUIRED_FSM_ID = planar.REQUIRED_FSM_ID
REQUIRED_START_MODE = planar.REQUIRED_FSM_MODE
ALLOWED_RUNNING_MODES = (0, 1)

CONFIRMATION = "G1 CLOSED LOOP RELATIVE GOAL"
DEFAULT_FORWARD_M = 0.25
DEFAULT_LEFT_M = 0.0
DEFAULT_DURATION_SECONDS = 8.0
DEFAULT_SDK_ROOT = planar.DEFAULT_SDK_ROOT
DEFAULT_LOCK_PATH = Path("/tmp/g1_locomotion_command_owner.lock")
DEFAULT_TRACE_DIR = Path.home() / "unitree_g1_vibes" / "telemetry" / "navigation"


class SafetyAbort(RuntimeError):
    """A fail-closed runtime condition that requires immediate stop."""


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float
    stamp_ns: int
    received_at: float
    sequence: int


@dataclass(frozen=True)
class GoalGeometry:
    start: Pose2D
    target_x: float
    target_y: float
    forward_m: float
    left_m: float
    distance_m: float
    direction_x: float
    direction_y: float


@dataclass(frozen=True)
class ControlMetrics:
    remaining_m: float
    body_error_x_m: float
    body_error_y_m: float
    displacement_m: float
    cross_track_m: float
    yaw_drift_rad: float


def wrap_angle(value: float) -> float:
    """Wrap one finite angle to [-pi, pi)."""

    if not math.isfinite(value):
        raise ValueError("angle must be finite")
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def validate_goal(
    forward_m: float,
    left_m: float,
    duration_s: float,
) -> tuple[float, float, float]:
    """Validate the fixed Stage-1 body-relative goal envelope."""

    forward = float(forward_m)
    left = float(left_m)
    duration = float(duration_s)
    if not all(math.isfinite(value) for value in (forward, left, duration)):
        raise ValueError("goal and duration values must be finite")
    distance = math.hypot(forward, left)
    if not GOAL_TOLERANCE_M < distance <= MAX_GOAL_DISTANCE_M:
        raise ValueError(
            f"body-relative goal distance must be in "
            f"({GOAL_TOLERANCE_M:.2f}, {MAX_GOAL_DISTANCE_M:.2f}] m"
        )
    if not 0.0 < duration <= MAX_DURATION_SECONDS:
        raise ValueError(
            f"--max-duration must be in (0, {MAX_DURATION_SECONDS:.1f}] seconds"
        )
    return forward, left, duration


def latch_goal(start: Pose2D, forward_m: float, left_m: float) -> GoalGeometry:
    """Convert a body-relative goal once into the startup odometry frame."""

    forward, left, _ = validate_goal(forward_m, left_m, DEFAULT_DURATION_SECONDS)
    cosine = math.cos(start.yaw)
    sine = math.sin(start.yaw)
    target_x = start.x + cosine * forward - sine * left
    target_y = start.y + sine * forward + cosine * left
    distance = math.hypot(forward, left)
    return GoalGeometry(
        start=start,
        target_x=target_x,
        target_y=target_y,
        forward_m=forward,
        left_m=left,
        distance_m=distance,
        direction_x=(target_x - start.x) / distance,
        direction_y=(target_y - start.y) / distance,
    )


def control_metrics(goal: GoalGeometry, pose: Pose2D) -> ControlMetrics:
    """Return goal error in the current body frame and safety geometry."""

    dx = goal.target_x - pose.x
    dy = goal.target_y - pose.y
    cosine = math.cos(pose.yaw)
    sine = math.sin(pose.yaw)
    body_x = cosine * dx + sine * dy
    body_y = -sine * dx + cosine * dy
    from_start_x = pose.x - goal.start.x
    from_start_y = pose.y - goal.start.y
    cross_track = abs(
        -goal.direction_y * from_start_x + goal.direction_x * from_start_y
    )
    return ControlMetrics(
        remaining_m=math.hypot(dx, dy),
        body_error_x_m=body_x,
        body_error_y_m=body_y,
        displacement_m=math.hypot(from_start_x, from_start_y),
        cross_track_m=cross_track,
        yaw_drift_rad=abs(wrap_angle(pose.yaw - goal.start.yaw)),
    )


def proportional_velocity(metrics: ControlMetrics) -> tuple[float, float, float]:
    """Compute a norm-limited omnidirectional command; yaw stays uncommanded."""

    vx = PROPORTIONAL_GAIN * metrics.body_error_x_m
    vy = PROPORTIONAL_GAIN * metrics.body_error_y_m
    vy = max(-MAX_ABS_LATERAL_MPS, min(MAX_ABS_LATERAL_MPS, vy))
    norm = math.hypot(vx, vy)
    if norm > MAX_SPEED_MPS:
        scale = MAX_SPEED_MPS / norm
        vx *= scale
        vy *= scale
    return vx, vy, 0.0


def require_running_fsm(client: Any) -> tuple[int, int]:
    """Require FSM 501 and only its observed static/stepping submodes."""

    fsm_id = walk_safety._integer_reply(client.GetFsmId(), "GetFsmId")
    fsm_mode = walk_safety._integer_reply(
        walk_safety.get_fsm_mode(client), "GetFsmMode"
    )
    if fsm_id != REQUIRED_FSM_ID:
        raise SafetyAbort(
            f"FSM changed: required {REQUIRED_FSM_ID}, observed {fsm_id}"
        )
    if fsm_mode not in ALLOWED_RUNNING_MODES:
        raise SafetyAbort(
            f"fsm_mode changed outside {ALLOWED_RUNNING_MODES}: observed {fsm_mode}"
        )
    return fsm_id, fsm_mode


class OdomTracker:
    """Validate the exact normalized odometry contract and retain one sample."""

    def __init__(
        self,
        *,
        max_pose_jump_m: float = MAX_POSE_JUMP_M,
        max_yaw_jump_rad: float = MAX_YAW_JUMP_RAD,
    ) -> None:
        limits = (float(max_pose_jump_m), float(max_yaw_jump_rad))
        if not all(math.isfinite(value) and value > 0.0 for value in limits):
            raise ValueError("odometry jump limits must be finite and positive")
        self.max_pose_jump_m = limits[0]
        self.max_yaw_jump_rad = limits[1]
        self.latest: Optional[Pose2D] = None
        self.fatal_error: Optional[str] = None
        self._sequence = 0

    def accept(self, message: Any, received_at: float) -> None:
        try:
            if message.header.frame_id != ODOM_FRAME:
                raise ValueError(
                    f"odometry frame is {message.header.frame_id!r}; expected {ODOM_FRAME!r}"
                )
            if message.child_frame_id != BASE_FRAME:
                raise ValueError(
                    f"odometry child frame is {message.child_frame_id!r}; "
                    f"expected {BASE_FRAME!r}"
                )
            stamp_ns = (
                int(message.header.stamp.sec) * 1_000_000_000
                + int(message.header.stamp.nanosec)
            )
            if stamp_ns <= 0:
                raise ValueError("odometry timestamp is zero")
            position = message.pose.pose.position
            orientation = message.pose.pose.orientation
            values = (
                float(position.x),
                float(position.y),
                float(orientation.x),
                float(orientation.y),
                float(orientation.z),
                float(orientation.w),
                float(received_at),
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError("odometry contains a non-finite pose or receive time")
            qx, qy, qz, qw = values[2:6]
            norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if abs(norm - 1.0) > 1.0e-3:
                raise ValueError(f"odometry quaternion norm is invalid: {norm:.6f}")
            qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
            yaw = math.atan2(
                2.0 * (qw * qz + qx * qy),
                1.0 - 2.0 * (qy * qy + qz * qz),
            )
            previous = self.latest
            if previous is not None:
                if stamp_ns <= previous.stamp_ns:
                    raise ValueError("odometry timestamp did not increase")
                translation_jump = math.hypot(values[0] - previous.x, values[1] - previous.y)
                yaw_jump = abs(wrap_angle(yaw - previous.yaw))
                if translation_jump > self.max_pose_jump_m:
                    raise ValueError(
                        f"odometry pose jump {translation_jump:.3f} m exceeds "
                        f"{self.max_pose_jump_m:.2f} m"
                    )
                if yaw_jump > self.max_yaw_jump_rad:
                    raise ValueError(
                        f"odometry yaw jump {math.degrees(yaw_jump):.1f} deg exceeds "
                        f"{math.degrees(self.max_yaw_jump_rad):.0f} deg"
                    )
            self._sequence += 1
            self.latest = Pose2D(
                x=values[0],
                y=values[1],
                yaw=yaw,
                stamp_ns=stamp_ns,
                received_at=values[6],
                sequence=self._sequence,
            )
        except (AttributeError, TypeError, ValueError, OverflowError) as error:
            self.fatal_error = str(error)


class RosOdomSource:
    """Lazy ROS owner so dry-run imports no ROS client library or DDS layer."""

    def __init__(self, node_name: str = "g1_relative_goal_probe") -> None:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )

        self.rclpy = rclpy
        rclpy.init(args=None)
        self.node = rclpy.create_node(node_name)
        self.tracker = OdomTracker()
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.subscription = self.node.create_subscription(
            Odometry,
            ODOM_TOPIC,
            lambda message: self.tracker.accept(message, time.monotonic()),
            qos,
        )

    @property
    def latest(self) -> Optional[Pose2D]:
        return self.tracker.latest

    @property
    def fatal_error(self) -> Optional[str]:
        return self.tracker.fatal_error

    def poll(self, timeout_sec: float) -> None:
        self.rclpy.spin_once(self.node, timeout_sec=max(0.0, float(timeout_sec)))

    def publisher_count(self) -> int:
        return len(self.node.get_publishers_info_by_topic(ODOM_TOPIC))

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class CommandOwnerLock:
    """A cooperative process lock shared by reviewed G1 command tools."""

    def __init__(
        self,
        path: Path = DEFAULT_LOCK_PATH,
        tool_name: str = "g1_relative_goal_probe",
    ) -> None:
        self.path = Path(path)
        self.tool_name = str(tool_name)
        self._stream = None

    def __enter__(self):
        self._stream = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._stream.seek(0)
            owner = self._stream.read().strip() or "unknown"
            self._stream.close()
            self._stream = None
            raise SafetyAbort(f"another G1 command owner holds {self.path}: {owner}") from error
        self._stream.seek(0)
        self._stream.truncate()
        self._stream.write(f"pid={os.getpid()} tool={self.tool_name}\n")
        self._stream.flush()
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        if self._stream is not None:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
            self._stream.close()
            self._stream = None


def _pose_record(pose: Pose2D) -> dict[str, Any]:
    record = asdict(pose)
    record["yaw_deg"] = math.degrees(pose.yaw)
    return record


def _wait_for_initial_odom(
    source: Any,
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> Pose2D:
    deadline = monotonic() + INITIAL_ODOM_TIMEOUT_SECONDS
    while monotonic() < deadline:
        source.poll(0.05)
        if source.fatal_error:
            raise SafetyAbort(f"invalid odometry: {source.fatal_error}")
        if source.publisher_count() != 1:
            continue
        sample = source.latest
        if sample is not None and monotonic() - sample.received_at <= ODOM_STALE_SECONDS:
            return sample
    raise SafetyAbort(
        f"no fresh, single-publisher {ODOM_TOPIC} sample within "
        f"{INITIAL_ODOM_TIMEOUT_SECONDS:.1f} s"
    )


def execute_relative_goal(
    client: Any,
    source: Any,
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run one bounded feedback goal and always finish with a zero burst."""

    forward, left, max_duration = validate_goal(forward_m, left_m, max_duration_s)
    initial = _wait_for_initial_odom(source, monotonic=monotonic)
    planar.require_stationary_fsm(client)
    command_count = 0
    last_pose = initial
    try:
        planar.send_zero_burst(client, sleep=sleep)
        planar.require_stationary_fsm(client)
        source.poll(0.0)
        if source.fatal_error:
            raise SafetyAbort(f"invalid odometry: {source.fatal_error}")
        start = source.latest
        if start is None or monotonic() - start.received_at > ODOM_STALE_SECONDS:
            raise SafetyAbort("odometry became stale before goal latch")
        goal = latch_goal(start, forward, left)
        trace["start_pose"] = _pose_record(start)
        trace["goal_odom"] = {
            "x": goal.target_x,
            "y": goal.target_y,
            "yaw": goal.start.yaw,
            "yaw_deg": math.degrees(goal.start.yaw),
        }

        started = monotonic()
        deadline = started + max_duration
        next_send = started
        next_fsm_check = started
        hold_started: Optional[float] = None
        progress_anchor_time = started
        progress_anchor_distance = goal.distance_m
        best_distance = goal.distance_m
        last_sequence = start.sequence
        last_pose = start

        while monotonic() < deadline:
            source.poll(0.0)
            now = monotonic()
            if source.fatal_error:
                raise SafetyAbort(f"invalid odometry: {source.fatal_error}")
            pose = source.latest
            if pose is None or now - pose.received_at > ODOM_STALE_SECONDS:
                raise SafetyAbort(
                    f"odometry stale for more than {ODOM_STALE_SECONDS:.2f} s"
                )
            if source.publisher_count() != 1:
                raise SafetyAbort(f"{ODOM_TOPIC} publisher count changed from exactly one")

            if now >= next_fsm_check:
                require_running_fsm(client)
                next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS

            metrics = control_metrics(goal, pose)
            if metrics.displacement_m > GEOFENCE_RADIUS_M:
                raise SafetyAbort(
                    f"geofence exceeded: {metrics.displacement_m:.3f} m from start"
                )
            if metrics.cross_track_m > MAX_CROSS_TRACK_M:
                raise SafetyAbort(
                    f"cross-track error exceeded: {metrics.cross_track_m:.3f} m"
                )
            if metrics.yaw_drift_rad > MAX_YAW_DRIFT_RAD:
                raise SafetyAbort(
                    f"yaw drift exceeded: {math.degrees(metrics.yaw_drift_rad):.1f} deg"
                )
            if metrics.remaining_m > min(
                goal.distance_m + MAX_DIVERGENCE_M,
                best_distance + MAX_DIVERGENCE_M,
            ):
                raise SafetyAbort(
                    f"goal error diverged to {metrics.remaining_m:.3f} m"
                )

            if pose.sequence != last_sequence:
                last_sequence = pose.sequence
                last_pose = pose
                best_distance = min(best_distance, metrics.remaining_m)
                if metrics.remaining_m <= (
                    progress_anchor_distance - STALL_REQUIRED_IMPROVEMENT_M
                ):
                    progress_anchor_distance = metrics.remaining_m
                    progress_anchor_time = now
                elif (
                    metrics.remaining_m > GOAL_TOLERANCE_M
                    and now - progress_anchor_time >= STALL_WINDOW_SECONDS
                ):
                    raise SafetyAbort(
                        f"stalled: less than {STALL_REQUIRED_IMPROVEMENT_M:.2f} m "
                        f"improvement in {STALL_WINDOW_SECONDS:.1f} s"
                    )

            if metrics.remaining_m <= GOAL_TOLERANCE_M:
                if hold_started is None:
                    hold_started = now
                velocity = (0.0, 0.0, 0.0)
                if now - hold_started >= GOAL_HOLD_SECONDS:
                    trace["final_pose"] = _pose_record(pose)
                    trace["final_metrics"] = asdict(metrics)
                    trace["command_count"] = command_count
                    return {
                        "status": "success",
                        "reason": "goal tolerance held continuously",
                        "command_count": command_count,
                        "final_pose": pose,
                        "final_metrics": metrics,
                    }
            else:
                hold_started = None
                velocity = proportional_velocity(metrics)

            walk_safety._rpc_code(
                client.SetVelocity(*velocity, WATCHDOG_SECONDS),
                f"closed-loop velocity request {command_count + 1}",
            )
            command_count += 1
            trace["samples"].append(
                {
                    "elapsed_s": now - started,
                    "pose": _pose_record(pose),
                    "metrics": asdict(metrics),
                    "command": {"vx": velocity[0], "vy": velocity[1], "omega": 0.0},
                }
            )
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)

        metrics = control_metrics(goal, last_pose)
        raise SafetyAbort(
            f"timeout after {max_duration:.1f} s with {metrics.remaining_m:.3f} m remaining"
        )
    finally:
        planar.send_zero_burst(client, sleep=sleep)


def _configure_local_ros_environment() -> None:
    required = {
        "ROS_LOCALHOST_ONLY": "1",
        "ROS_DOMAIN_ID": LOCAL_ROS_DOMAIN,
        "ROS2_DISABLE_DAEMON": "1",
        "RMW_IMPLEMENTATION": RMW_IMPLEMENTATION,
    }
    for name, expected in required.items():
        actual = os.environ.get(name)
        if actual not in (None, expected):
            raise SafetyAbort(
                f"{name}={actual!r}; expected {expected!r} for the isolated LIO graph"
            )
        os.environ[name] = expected


def _default_trace_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return DEFAULT_TRACE_DIR / f"relative_goal_{stamp}_pid{os.getpid()}.json"


def _resolve_trace_path(value: Optional[str]) -> Path:
    path = _default_trace_path() if not value else Path(value).expanduser()
    path = path.resolve(strict=False)
    if path.suffix.lower() != ".json":
        raise ValueError("--output must end in .json")
    if path.exists():
        raise FileExistsError(f"refusing existing trace: {path}")
    return path


def _write_trace(path: Path, trace: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(trace, stream, indent=2, sort_keys=True)
        stream.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--forward", type=float, default=DEFAULT_FORWARD_M)
    parser.add_argument("--left", type=float, default=DEFAULT_LEFT_M)
    parser.add_argument(
        "--max-duration", type=float, default=DEFAULT_DURATION_SECONDS
    )
    parser.add_argument("--output")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feet-loaded", action="store_true")
    parser.add_argument("--harness", action="store_true")
    parser.add_argument("--clear-area", action="store_true")
    parser.add_argument("--operator-ready", action="store_true")
    parser.add_argument("--confirmation", default="")
    return parser


def _new_trace(
    args: argparse.Namespace,
    forward: float,
    left: float,
    duration: float,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "scope": "supervised_bounded_relative_goal",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "ended_at_utc": None,
        "status": "starting",
        "reason": "",
        "interface": args.interface,
        "odom_topic": ODOM_TOPIC,
        "odom_frame": ODOM_FRAME,
        "base_frame": BASE_FRAME,
        "body_goal_m": {"forward": forward, "left": left},
        "max_duration_s": duration,
        "thresholds": {
            "max_goal_distance_m": MAX_GOAL_DISTANCE_M,
            "max_speed_mps": MAX_SPEED_MPS,
            "max_abs_lateral_mps": MAX_ABS_LATERAL_MPS,
            "proportional_gain": PROPORTIONAL_GAIN,
            "goal_tolerance_m": GOAL_TOLERANCE_M,
            "goal_hold_s": GOAL_HOLD_SECONDS,
            "odom_stale_s": ODOM_STALE_SECONDS,
            "max_pose_jump_m": MAX_POSE_JUMP_M,
            "max_yaw_jump_deg": math.degrees(MAX_YAW_JUMP_RAD),
            "geofence_radius_m": GEOFENCE_RADIUS_M,
            "max_cross_track_m": MAX_CROSS_TRACK_M,
            "max_yaw_drift_deg": math.degrees(MAX_YAW_DRIFT_RAD),
            "stall_window_s": STALL_WINDOW_SECONDS,
            "stall_improvement_m": STALL_REQUIRED_IMPROVEMENT_M,
            "max_divergence_m": MAX_DIVERGENCE_M,
            "firmware_watchdog_s": WATCHDOG_SECONDS,
        },
        "required_start_state": {"fsm_id": 501, "fsm_mode": 0},
        "allowed_running_modes": list(ALLOWED_RUNNING_MODES),
        "omega_commanded": False,
        "mode_transition_requested": False,
        "samples": [],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        forward, left, duration = validate_goal(
            args.forward, args.left, args.max_duration
        )
        trace_path = _resolve_trace_path(args.output)
    except (ValueError, FileExistsError) as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 closed-loop relative-goal plan")
    print(f"  body goal: forward {forward:+.3f} m, left {left:+.3f} m")
    print(f"  feedback: {ODOM_TOPIC}, exact {ODOM_FRAME} -> {BASE_FRAME}")
    print(f"  command: vx/vy proportional, norm <= {MAX_SPEED_MPS:.2f} m/s, omega=0")
    print(
        f"  completion: <= {GOAL_TOLERANCE_M:.2f} m held "
        f"{GOAL_HOLD_SECONDS:.2f} s; deadline {duration:.1f} s"
    )
    print(f"  trace: {trace_path}")
    if not args.execute:
        print("[DRY RUN] No ROS/Unitree SDK import, DDS participant, file, or command occurred.")
        return 0

    required_attestations = {
        "--feet-loaded": args.feet_loaded,
        "--harness": args.harness,
        "--clear-area": args.clear_area,
        "--operator-ready": args.operator_ready,
    }
    missing = [name for name, present in required_attestations.items() if not present]
    if missing:
        print("[REFUSED] missing execute attestations: " + ", ".join(missing))
        return 2
    if args.confirmation != CONFIRMATION:
        print(f"[REFUSED] provide --confirmation '{CONFIRMATION}'")
        return 2

    trace = _new_trace(args, forward, left, duration)
    source = None
    exit_code = 3

    def _interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        if trace_path.exists():
            raise FileExistsError(f"refusing existing trace: {trace_path}")
        planar.validate_interface(args.interface)
        sdk_root = planar.resolve_sdk_root(args.sdk_root)
        _configure_local_ros_environment()
        with CommandOwnerLock():
            source = RosOdomSource()
            sdk = planar.load_sdk(sdk_root)
            print(f"Verified SDK import: {sdk['origin']}")
            sdk["ChannelFactoryInitialize"](0, args.interface)
            client = sdk["LocoClient"]()
            client.SetTimeout(planar.RPC_TIMEOUT_SECONDS)
            client.Init()
            start_state = planar.require_stationary_fsm(client)
            print(
                f"Verified start state: FSM {start_state[0]}, fsm_mode {start_state[1]}"
            )
            result = execute_relative_goal(
                client, source, forward, left, duration, trace
            )
            trace["status"] = result["status"]
            trace["reason"] = result["reason"]
            print(
                f"[COMPLETE] {result['reason']}; "
                f"remaining {result['final_metrics'].remaining_m:.3f} m"
            )
            exit_code = 0
    except KeyboardInterrupt:
        trace["status"] = "interrupted"
        trace["reason"] = "SIGINT/SIGTERM or keyboard interruption"
        print("[INTERRUPTED] final zero burst was attempted; watchdog is 0.25 s")
        exit_code = 130
    except Exception as error:
        trace["status"] = "aborted"
        trace["reason"] = str(error)
        print(f"[ABORTED] {error}")
        exit_code = 3
    finally:
        if source is not None:
            source.close()
        trace["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            _write_trace(trace_path, trace)
            print(f"Trace written: {trace_path}")
        except Exception as error:
            print(f"[TRACE ERROR] {error}")
            if exit_code == 0:
                exit_code = 3
        signal.signal(signal.SIGTERM, previous_sigterm)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
