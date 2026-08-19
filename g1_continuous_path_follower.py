#!/usr/bin/env python3
"""Persistent Nav2-path follower for a supervised Unitree G1.

Unlike the earlier pulse/replan dashboard, this process owns one continuous
20 Hz locomotion command stream for the complete mission.  Nav2 replanning is
asynchronous: the last valid path remains active while a newer path is being
computed, so a normal replan never inserts a zero-velocity command.  The
tracker commands only bounded body-frame forward/reverse velocity and yaw
rate; ``vy`` is always exactly zero.  Reverse is limited to a nearby path
tangent already aligned with the robot's backward axis.

The program never changes FSM.  Execution requires an already active exact
FSM 501/fsm_mode 0, the four physical attestations, an exact confirmation
token, fresh single-publisher FAST-LIO odometry, a valid held map-to-odom
correction with independently monitored RTAB-Map liveness, a green
planning-health topic, Nav2's ComputePathToPose server, a cooperative command
owner lock, and a non-overwriting JSON trace.  Any failed runtime gate sends
an immediate redundant zero burst; link/process loss is independently bounded
by the 250 ms firmware watchdog attached to each request.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable, Optional


VIBES_ROOT = Path(__file__).resolve().parent
NAV_PACKAGE_SOURCE = Path("/home/jykd/g1_nav2_ws/src/g1_nav_dashboard")
if str(VIBES_ROOT) not in sys.path:
    sys.path.insert(0, str(VIBES_ROOT))
if str(NAV_PACKAGE_SOURCE) not in sys.path:
    sys.path.insert(0, str(NAV_PACKAGE_SOURCE))

import g1_relative_goal_probe as base
from g1_nav_dashboard.continuous_tracking import (
    ANGULAR_ACCEL_LIMIT_RAD_S2,
    CONTROL_HZ,
    GOAL_POSITION_TOLERANCE_M,
    GOAL_YAW_TOLERANCE_RAD,
    FINAL_YAW_BLEND_DISTANCE_M,
    FINAL_YAW_BLEND_MAX_DELTA_RAD,
    FINAL_YAW_POSITION_EXIT_M,
    LINEAR_ACCEL_LIMIT_MPS2,
    LOOKAHEAD_M,
    MAX_FINAL_YAW_OMEGA_RAD_S,
    MAX_FORWARD_MPS,
    MAX_REVERSE_MPS,
    MIN_TRACK_FORWARD_MPS,
    MAX_ROTATE_OMEGA_RAD_S,
    MAX_TRACK_OMEGA_RAD_S,
    ROTATE_IN_PLACE_ENTER_THRESHOLD_RAD,
    ROTATE_IN_PLACE_EXIT_THRESHOLD_RAD,
    REVERSE_ENTER_DISTANCE_M,
    REVERSE_EXIT_DISTANCE_M,
    REVERSE_ENTER_HEADING_RAD,
    REVERSE_EXIT_HEADING_RAD,
    REVERSE_ENTER_REMAINING_PATH_M,
    REVERSE_EXIT_REMAINING_PATH_M,
    REVERSE_ENTER_CROSS_TRACK_M,
    REVERSE_EXIT_CROSS_TRACK_M,
    TrackingCommand,
    tracking_command,
    wrap_angle,
)
from g1_nav_dashboard.correction_monitor import MapCorrectionMonitor
from g1_nav_dashboard.local_collision_geometry import (
    decode_canonical_xyz,
    evaluate_swept_footprint,
    rigid_transform_xyz,
)
from g1_nav_dashboard.map_geometry import compose_planar_pose, quaternion_to_yaw
from g1_nav_dashboard.mission_contract import (
    MISSION_MAX_ABS_X_M,
    MISSION_MAX_ABS_Y_M,
)
from g1_nav_dashboard.reviewed_plan_v2 import (
    REVIEWED_PLAN_SCHEMA_VERSION,
    REVIEWED_PLAN_SCOPE as _SHARED_REVIEWED_PLAN_SCOPE,
    LoadedReviewedPlan as ReviewedPlan,
    load_reviewed_plan as _load_reviewed_plan_v2,
    reviewed_points_digest,
)


SafetyAbort = base.SafetyAbort
COMMAND_PERIOD_SECONDS = 1.0 / CONTROL_HZ
WATCHDOG_SECONDS = base.WATCHDOG_SECONDS
ODOM_TOPIC = base.ODOM_TOPIC
ODOM_FRAME = base.ODOM_FRAME
BASE_FRAME = base.BASE_FRAME
REQUIRED_FSM_ID = base.REQUIRED_FSM_ID
REQUIRED_START_MODE = base.REQUIRED_START_MODE

MAP_FRAME = "map"
READY_TOPIC = "/g1/navigation/planning_ready"
ACTION_NAME = "/compute_path_to_pose"
MID360_OBSTACLE_TOPIC = "/g1/navigation/obstacle_cloud"
RGBD_OBSTACLE_TOPIC = "/g1/navigation/rgbd_obstacle_cloud"
COLLISION_SOURCES = {
    "mid360": {
        "topic": MID360_OBSTACLE_TOPIC,
        "frame": "fastlio_body",
        "receive_stale_s": 0.30,
        "header_stale_s": 0.50,
    },
    "rgbd": {
        "topic": RGBD_OBSTACLE_TOPIC,
        "frame": "d435_color_optical_frame",
        "receive_stale_s": 0.60,
        "header_stale_s": 0.80,
    },
}
PLANNER_ID = "GridBased"
REPLAN_PERIOD_SECONDS = 0.75
INITIAL_READY_TIMEOUT_SECONDS = 10.0
ODOM_RECEIVE_STALE_SECONDS = 0.30
ODOM_HEADER_STALE_SECONDS = 0.50
ODOM_FUTURE_TOLERANCE_SECONDS = 0.15
READY_STALE_SECONDS = 0.75
TF_FUTURE_TOLERANCE_SECONDS = 0.15
PATH_STALE_SECONDS = 10.0
MAX_PATH_CROSS_TRACK_M = 0.30
MAX_MISSION_SECONDS = 120.0
MAX_PLAN_FAILURES = 4
STALL_WINDOW_SECONDS = 10.0
STALL_IMPROVEMENT_M = 0.025
STALL_MIN_ACTIVE_SPEED_MPS = 0.10
STALL_MAX_SAMPLE_INTERVAL_SECONDS = 0.25
ARRIVAL_HOLD_SECONDS = 0.60
POST_STOP_OBSERVE_SECONDS = 3.0
FSM_CHECK_PERIOD_SECONDS = 0.25
CALLBACK_DRAIN_LIMIT = 64
CALLBACK_DRAIN_BUDGET_SECONDS = 0.010
CONFIRMATION = "G1 CONTINUOUS NAV2 PATH"
DEFAULT_TRACE_DIR = (
    Path.home() / "unitree_g1_vibes" / "telemetry" / "navigation" / "continuous_path"
)
TRANSLATION_MODES = frozenset(("track", "reverse"))
# The legacy controller follows a complete global path and intentionally keeps
# it active while replanning.  That is incompatible with the new rolling
# local-horizon contract.  Refuse every physical invocation until the child
# integrates the generation-bound supervisor immediately before each RPC and
# passes the staged release evidence; dry-run inspection remains available.
ROLLING_HORIZON_EXECUTION_RELEASED = False
REVIEWED_PLAN_SCOPE = _SHARED_REVIEWED_PLAN_SCOPE
REVIEWED_PLAN_MAX_AGE_SECONDS = 15.0
REVIEWED_PLAN_FUTURE_TOLERANCE_SECONDS = 1.0


class TranslationProgressWatchdog:
    """Detect no-progress from accumulated active translation-command time.

    Rotate/final-yaw/braking phases pause the clock.  A track/reverse direction
    change starts a new window, while repeated rotate/track churn in the same
    direction cannot postpone a real stall indefinitely.
    """

    def __init__(
        self,
        *,
        window_s: float = STALL_WINDOW_SECONDS,
        improvement_m: float = STALL_IMPROVEMENT_M,
        minimum_active_speed_mps: float = STALL_MIN_ACTIVE_SPEED_MPS,
        maximum_sample_interval_s: float = STALL_MAX_SAMPLE_INTERVAL_SECONDS,
    ) -> None:
        self.window_s = float(window_s)
        self.improvement_m = float(improvement_m)
        self.minimum_active_speed_mps = float(minimum_active_speed_mps)
        self.maximum_sample_interval_s = float(maximum_sample_interval_s)
        self.last_observed_at: Optional[float] = None
        self.last_sent_mode: Optional[str] = None
        self.last_sent_vx_mps = 0.0
        self.translation_mode: Optional[str] = None
        self.anchor_distance = math.inf
        self.active_translation_s = 0.0

    def evaluate(
        self,
        now: float,
        mode: str,
        goal_distance_m: float,
    ) -> bool:
        """Advance from the last sent command and assess before the next send."""

        now = float(now)
        distance = float(goal_distance_m)
        if self.last_observed_at is not None:
            interval = min(
                max(0.0, now - self.last_observed_at),
                self.maximum_sample_interval_s,
            )
            if (
                self.last_sent_mode in TRANSLATION_MODES
                and abs(self.last_sent_vx_mps) >= self.minimum_active_speed_mps
            ):
                self.active_translation_s += interval
        self.last_observed_at = now

        # Measured progress is real even when it occurs during a commanded
        # rotate: the suspended/soft-mat G1 can translate while turning.  Such
        # progress must reset the no-progress budget before translation resumes.
        if (
            not math.isinf(self.anchor_distance)
            and distance <= self.anchor_distance - self.improvement_m
        ):
            self.anchor_distance = distance
            self.active_translation_s = 0.0

        if mode in TRANSLATION_MODES:
            if self.translation_mode != mode:
                self.translation_mode = mode
                self.active_translation_s = 0.0
                self.anchor_distance = distance
            elif math.isinf(self.anchor_distance):
                self.anchor_distance = distance

        if mode not in TRANSLATION_MODES:
            return False
        if math.isinf(self.anchor_distance):
            self.anchor_distance = distance
            return False
        return self.active_translation_s >= self.window_s

    def mark_sent(self, mode: str, vx_mps: float) -> None:
        """Record a command only after its RPC has succeeded."""

        self.last_sent_mode = str(mode)
        self.last_sent_vx_mps = float(vx_mps)

    def observe(
        self,
        now: float,
        mode: str,
        goal_distance_m: float,
        vx_mps: float,
    ) -> bool:
        """Replay/test convenience for a command known to have been sent."""

        stalled = self.evaluate(now, mode, goal_distance_m)
        self.mark_sent(mode, vx_mps)
        return stalled

    def age_s(self, now: float) -> float:
        del now
        return self.active_translation_s


def _reviewed_points_digest(
    points: tuple[tuple[float, float], ...],
) -> str:
    """Compatibility wrapper for the shared canonical point digest."""

    return reviewed_points_digest(points)


def load_reviewed_plan(
    value: str,
    mission_start: tuple[float, float, float],
    goal: tuple[float, float, float],
) -> ReviewedPlan:
    """Load the exact shared v2 identity approved by the locked dashboard."""

    reviewed = _load_reviewed_plan_v2(
        value,
        expected_mission_start=mission_start,
        expected_final_target=goal,
        max_age_seconds=REVIEWED_PLAN_MAX_AGE_SECONDS,
        future_tolerance_seconds=REVIEWED_PLAN_FUTURE_TOLERANCE_SECONDS,
    )
    geometry_error = _validate_path_geometry(
        mission_start,
        reviewed.planned_from,
        reviewed.route_endpoint,
        reviewed.points,
    )
    if geometry_error is not None:
        raise ValueError(f"reviewed plan rejected: {geometry_error}")
    return reviewed


def validate_mission_request(
    mission_start: tuple[float, float, float],
    goal: tuple[float, float, float],
    max_duration_s: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    values = (*mission_start, *goal, float(max_duration_s))
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("mission start, goal, and duration must be finite")
    duration = float(max_duration_s)
    if not 0.0 < duration <= MAX_MISSION_SECONDS:
        raise ValueError(f"--max-duration must be in (0, {MAX_MISSION_SECONDS:.0f}] s")
    dx = float(goal[0]) - float(mission_start[0])
    dy = float(goal[1]) - float(mission_start[1])
    if abs(dx) > MISSION_MAX_ABS_X_M or abs(dy) > MISSION_MAX_ABS_Y_M:
        raise ValueError(
            "goal exceeds the session-start map envelope: "
            f"dx={dx:+.3f} m (limit +/-{MISSION_MAX_ABS_X_M:.1f}), "
            f"dy={dy:+.3f} m (limit +/-{MISSION_MAX_ABS_Y_M:.1f})"
        )
    if math.hypot(dx, dy) <= GOAL_POSITION_TOLERANCE_M:
        raise ValueError("goal is already inside the position tolerance")
    return (
        tuple(float(value) for value in mission_start),
        tuple(float(value) for value in goal),
        duration,
    )


def _configure_local_ros_environment() -> None:
    required = {
        "ROS_LOCALHOST_ONLY": "1",
        "ROS_DOMAIN_ID": base.LOCAL_ROS_DOMAIN,
        "ROS2_DISABLE_DAEMON": "1",
        "RMW_IMPLEMENTATION": base.RMW_IMPLEMENTATION,
    }
    for name, expected in required.items():
        actual = os.environ.get(name)
        if actual not in (None, expected):
            raise SafetyAbort(f"{name}={actual!r}; expected {expected!r}")
        os.environ[name] = expected


def _default_trace_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return DEFAULT_TRACE_DIR / f"continuous_path_{stamp}_pid{os.getpid()}.json"


def _resolve_trace_path(value: Optional[str]) -> Path:
    path = (_default_trace_path() if not value else Path(value).expanduser()).resolve(
        strict=False
    )
    if path.suffix.lower() != ".json":
        raise ValueError("--output must end in .json")
    if path.exists():
        raise FileExistsError(f"refusing existing trace: {path}")
    return path


def _write_trace(path: Path, trace: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(trace, stream, indent=2, sort_keys=True)
        stream.write("\n")


class NavigationSource:
    """One lazy ROS node owning feedback, TF, and asynchronous replanning."""

    def __init__(
        self,
        goal_pose: tuple[float, float, float],
        *,
        initial_path: tuple[tuple[float, float], ...] = (),
        initial_path_planned_from: Optional[tuple[float, float, float]] = None,
    ) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import ComputePathToPose
        from nav_msgs.msg import Odometry
        from rclpy.action import ActionClient
        from rclpy.duration import Duration
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from std_msgs.msg import Bool
        from sensor_msgs.msg import PointCloud2
        from tf2_ros import Buffer, TransformListener

        self.rclpy = rclpy
        self.PoseStamped = PoseStamped
        self.ComputePathToPose = ComputePathToPose
        rclpy.init(args=None)
        self.node = rclpy.create_node("g1_continuous_path_follower")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            # Control must consume the newest state, never a queue of obsolete
            # poses after another callback temporarily occupies the executor.
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.odom_tracker = base.OdomTracker()
        self.node.create_subscription(
            Odometry,
            ODOM_TOPIC,
            lambda message: self.odom_tracker.accept(message, time.monotonic()),
            qos,
        )
        self.ready_value = False
        self.ready_received_at = 0.0
        self.node.create_subscription(Bool, READY_TOPIC, self._ready_callback, qos)
        self.tf_buffer = Buffer(cache_time=Duration(seconds=15.0))
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        self.action_client = ActionClient(self.node, ComputePathToPose, ACTION_NAME)
        self.collision_clouds: dict[str, tuple[Any, float]] = {}
        self.collision_decoded: dict[str, tuple[int, Any]] = {}
        self.collision_last_stamp: dict[str, int] = {}
        self.collision_errors: dict[str, str] = {}
        self.last_collision_guard: dict[str, Any] = {
            "state": "UNKNOWN",
            "reason": "collision guard has not run",
        }
        self.collision_subscriptions = []
        for source_name, config in COLLISION_SOURCES.items():
            subscription = self.node.create_subscription(
                PointCloud2,
                config["topic"],
                lambda message, name=source_name: self._collision_cloud_callback(
                    name, message
                ),
                sensor_qos,
            )
            self.collision_subscriptions.append(subscription)
        self.goal_pose = goal_pose
        self.path_points = tuple(initial_path)
        self.path_received_at = time.monotonic() if initial_path else 0.0
        self.path_version = 1 if initial_path else 0
        self.path_planned_from = initial_path_planned_from
        self.plan_pending = False
        self.plan_failures = 0
        self.last_plan_error = "" if initial_path else "no plan received"
        self._goal_future = None
        self._result_future = None
        self.correction_monitor = MapCorrectionMonitor()

    def _collision_cloud_callback(self, source_name: str, message: Any) -> None:
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
            message.header.stamp.nanosec
        )
        previous = self.collision_last_stamp.get(source_name)
        if stamp_ns <= 0:
            self.collision_errors[source_name] = "zero collision-cloud timestamp"
            return
        if previous is not None and stamp_ns <= previous:
            self.collision_errors[source_name] = (
                f"non-monotonic collision-cloud timestamp {stamp_ns} <= {previous}"
            )
            return
        self.collision_last_stamp[source_name] = stamp_ns
        self.collision_errors.pop(source_name, None)
        self.collision_clouds[source_name] = (message, time.monotonic())

    def _collision_abort(self, reason: str, **metadata: Any) -> None:
        self.last_collision_guard = {
            "state": "UNKNOWN",
            "reason": str(reason),
            **metadata,
        }
        raise SafetyAbort("local collision guard unavailable: " + str(reason))

    def collision_guard(
        self,
        now: float,
        vx_mps: float,
        omega_rad_s: float,
        previous_vx_mps: float,
        previous_omega_rad_s: float,
    ) -> dict[str, Any]:
        """Require exact-time MID-360 and RGB-D clearance in base_footprint."""

        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        odom = self.latest_odom
        if odom is None:
            self._collision_abort("odometry is unavailable for cross-time TF")
        now_ns = self.node.get_clock().now().nanoseconds
        points_by_source = {}
        source_metadata: dict[str, Any] = {}
        for source_name, config in COLLISION_SOURCES.items():
            error = self.collision_errors.get(source_name)
            if error:
                self._collision_abort(error, source=source_name)
            topic = str(config["topic"])
            publisher_count = len(self.node.get_publishers_info_by_topic(topic))
            if publisher_count != 1:
                self._collision_abort(
                    f"{topic} must have exactly one publisher; found {publisher_count}",
                    source=source_name,
                )
            received = self.collision_clouds.get(source_name)
            if received is None:
                self._collision_abort(f"waiting for {topic}", source=source_name)
            message, received_at = received
            receive_age = max(0.0, now - received_at)
            if receive_age > float(config["receive_stale_s"]):
                self._collision_abort(
                    f"{topic} reception stale for {receive_age:.3f} s",
                    source=source_name,
                )
            if message.header.frame_id != config["frame"]:
                self._collision_abort(
                    f"{topic} frame {message.header.frame_id!r}; expected {config['frame']!r}",
                    source=source_name,
                )
            stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
                message.header.stamp.nanosec
            )
            signed_header_age = (now_ns - stamp_ns) / 1.0e9
            if signed_header_age > float(config["header_stale_s"]):
                self._collision_abort(
                    f"{topic} header stale for {signed_header_age:.3f} s",
                    source=source_name,
                )
            if signed_header_age < -TF_FUTURE_TOLERANCE_SECONDS:
                self._collision_abort(
                    f"{topic} timestamp exceeds future tolerance",
                    source=source_name,
                )

            cached = self.collision_decoded.get(source_name)
            try:
                if cached is None or cached[0] != stamp_ns:
                    decoded = decode_canonical_xyz(
                        message.data,
                        width=message.width,
                        height=message.height,
                        point_step=message.point_step,
                        row_step=message.row_step,
                        is_bigendian=message.is_bigendian,
                        fields=message.fields,
                    )
                    self.collision_decoded[source_name] = (stamp_ns, decoded)
                else:
                    decoded = cached[1]
                transform = self.tf_buffer.lookup_transform_full(
                    BASE_FRAME,
                    Time(nanoseconds=int(odom.stamp_ns)),
                    str(message.header.frame_id),
                    Time.from_msg(message.header.stamp),
                    ODOM_FRAME,
                    timeout=Duration(seconds=0.01),
                )
                value = transform.transform
                transformed = rigid_transform_xyz(
                    decoded,
                    (
                        float(value.translation.x),
                        float(value.translation.y),
                        float(value.translation.z),
                    ),
                    (
                        float(value.rotation.x),
                        float(value.rotation.y),
                        float(value.rotation.z),
                        float(value.rotation.w),
                    ),
                )
            except (TransformException, ValueError, TypeError) as error:
                self._collision_abort(
                    f"{source_name} exact-time transform/decode failed: {error}",
                    source=source_name,
                )
            points_by_source[source_name] = transformed
            source_metadata[source_name] = {
                "topic": topic,
                "frame": str(message.header.frame_id),
                "stamp_ns": stamp_ns,
                "receive_age_s": receive_age,
                "header_age_s": max(0.0, signed_header_age),
                "point_count": int(transformed.shape[0]),
                "tf_mode": "exact cross-time through odom_lio",
            }

        decision = evaluate_swept_footprint(
            points_by_source,
            vx_mps=vx_mps,
            omega_rad_s=omega_rad_s,
            previous_vx_mps=previous_vx_mps,
            previous_omega_rad_s=previous_omega_rad_s,
        )
        metadata = {
            "state": decision.state,
            "reason": decision.reason,
            "nearest_clearance_m": (
                decision.nearest_clearance_m
                if math.isfinite(decision.nearest_clearance_m)
                else None
            ),
            "blocking_source": decision.blocking_source,
            "blocking_point_base_xyz": decision.blocking_point_base_xyz,
            "corridor_pose_count": decision.corridor_pose_count,
            "sources": source_metadata,
        }
        self.last_collision_guard = metadata
        if decision.state != "CLEAR":
            raise SafetyAbort("local collision guard " + decision.reason)
        return metadata

    def _ready_callback(self, message: Any) -> None:
        self.ready_value = bool(message.data)
        self.ready_received_at = time.monotonic()

    @property
    def fatal_error(self) -> Optional[str]:
        return self.odom_tracker.fatal_error

    @property
    def latest_odom(self):
        return self.odom_tracker.latest

    def poll(self, timeout_sec: float = 0.0) -> None:
        # rclpy.spin_once() executes at most one ready callback.  This source
        # owns odometry, readiness, TF and action callbacks, so calling it only
        # once per 20 Hz control cycle can starve odometry even while its ROS
        # publisher remains healthy.  Process one optionally blocking callback,
        # then drain a bounded batch without blocking.  The time/count bounds
        # preserve the command-loop deadline and sustained input loss still
        # fails through the unchanged freshness checks below.
        self.rclpy.spin_once(
            self.node, timeout_sec=max(0.0, float(timeout_sec))
        )
        deadline = time.monotonic() + CALLBACK_DRAIN_BUDGET_SECONDS
        for _ in range(CALLBACK_DRAIN_LIMIT - 1):
            if time.monotonic() >= deadline:
                break
            self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def odom_publisher_count(self) -> int:
        return len(self.node.get_publishers_info_by_topic(ODOM_TOPIC))

    def planner_available(self) -> bool:
        return self.action_client.server_is_ready()

    def planning_ready(self, now: float) -> bool:
        return (
            self.ready_value
            and self.ready_received_at > 0.0
            and now - self.ready_received_at <= READY_STALE_SECONDS
        )

    def current_map_pose(self, now: float) -> tuple[tuple[float, float, float], dict[str, float]]:
        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        if self.fatal_error:
            raise SafetyAbort(f"invalid odometry: {self.fatal_error}")
        odom = self.latest_odom
        if odom is None or now - odom.received_at > ODOM_RECEIVE_STALE_SECONDS:
            raise SafetyAbort(
                "odometry reception stale for more than "
                f"{ODOM_RECEIVE_STALE_SECONDS:.2f} s"
            )
        if self.odom_publisher_count() != 1:
            raise SafetyAbort(f"{ODOM_TOPIC} must have exactly one publisher")
        now_ns = self.node.get_clock().now().nanoseconds
        signed_odom_header_age = (now_ns - odom.stamp_ns) / 1.0e9
        if signed_odom_header_age > ODOM_HEADER_STALE_SECONDS:
            raise SafetyAbort(
                "odometry header stamp stale for more than "
                f"{ODOM_HEADER_STALE_SECONDS:.2f} s"
            )
        if signed_odom_header_age < -ODOM_FUTURE_TOLERANCE_SECONDS:
            raise SafetyAbort(
                "odometry header stamp exceeds the bounded future tolerance"
            )
        try:
            transform = self.tf_buffer.lookup_transform(
                MAP_FRAME, ODOM_FRAME, Time(), timeout=Duration(seconds=0.01)
            )
        except TransformException as error:
            raise SafetyAbort(f"map-to-odom TF unavailable: {error}") from error
        stamp_ns = int(transform.header.stamp.sec) * 1_000_000_000 + int(
            transform.header.stamp.nanosec
        )
        signed_age = (now_ns - stamp_ns) / 1.0e9
        age = max(0.0, signed_age)
        if stamp_ns <= 0:
            raise SafetyAbort("map-to-odom TF has a zero timestamp")
        if signed_age < -TF_FUTURE_TOLERANCE_SECONDS:
            raise SafetyAbort(
                "map-to-odom TF exceeds the bounded future tolerance"
            )
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        if not all(
            math.isfinite(value)
            for value in (translation.x, translation.y, translation.z)
        ):
            raise SafetyAbort("map-to-odom translation is non-finite")
        try:
            correction_yaw = quaternion_to_yaw(
                rotation.x, rotation.y, rotation.z, rotation.w
            )
        except ValueError as error:
            raise SafetyAbort(f"invalid map-to-odom quaternion: {error}") from error
        correction = (float(translation.x), float(translation.y), correction_yaw)
        correction_observation = self.correction_monitor.observe(correction, stamp_ns)
        if correction_observation.unsafe:
            raise SafetyAbort(correction_observation.detail)
        pose = compose_planar_pose(correction, (odom.x, odom.y, odom.yaw))
        return pose, {
            "tf_age_s": age,
            "odom_age_s": now - odom.received_at,
            "odom_header_age_s": max(0.0, signed_odom_header_age),
            "raw_odom_x": odom.x,
            "raw_odom_y": odom.y,
            "raw_odom_yaw": odom.yaw,
            "map_correction_x": correction[0],
            "map_correction_y": correction[1],
            "map_correction_yaw": correction[2],
            "map_correction_changed": correction_observation.changed_stamp,
            "map_correction_step_xy_m": correction_observation.step_xy_m,
            "map_correction_step_yaw_rad": correction_observation.step_yaw_rad,
            "map_correction_rate_xy_mps": correction_observation.rate_xy_mps,
            "map_correction_rate_yaw_rad_s": correction_observation.rate_yaw_rad_s,
            "map_correction_warning": correction_observation.warning,
        }

    def request_plan(self, current_pose: tuple[float, float, float]) -> bool:
        if self.plan_pending or not self.planner_available():
            return False
        goal = self.ComputePathToPose.Goal()
        goal.start = self._pose_stamped(current_pose)
        goal.goal = self._pose_stamped(self.goal_pose)
        goal.planner_id = PLANNER_ID
        goal.use_start = True
        self.plan_pending = True
        self.last_plan_error = "plan request pending"
        self._requested_from = current_pose
        self._goal_future = self.action_client.send_goal_async(goal)
        self._goal_future.add_done_callback(self._goal_response)
        return True

    def _pose_stamped(self, pose: tuple[float, float, float]):
        message = self.PoseStamped()
        message.header.frame_id = MAP_FRAME
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.pose.position.x = float(pose[0])
        message.pose.position.y = float(pose[1])
        message.pose.orientation.z = math.sin(float(pose[2]) / 2.0)
        message.pose.orientation.w = math.cos(float(pose[2]) / 2.0)
        return message

    def _plan_failed(self, message: str) -> None:
        self.plan_pending = False
        self.plan_failures += 1
        self.last_plan_error = str(message)

    def _goal_response(self, future: Any) -> None:
        try:
            handle = future.result()
            if handle is None or not handle.accepted:
                self._plan_failed("planner rejected goal")
                return
            self._result_future = handle.get_result_async()
            self.last_plan_error = "planner computing path"
            self._result_future.add_done_callback(self._plan_result)
        except Exception as error:
            self._plan_failed(f"planner goal response failed: {error}")

    def _plan_result(self, future: Any) -> None:
        try:
            response = future.result()
            path = response.result.path
            if path.header.frame_id != MAP_FRAME:
                self._plan_failed(f"planner path frame is {path.header.frame_id!r}")
                return
            points = tuple(
                (float(stamped.pose.position.x), float(stamped.pose.position.y))
                for stamped in path.poses
            )
            if len(points) < 2 or not all(
                math.isfinite(value) for point in points for value in point
            ):
                self._plan_failed("planner returned an empty or malformed path")
                return
            self.path_points = points
            self.path_received_at = time.monotonic()
            self.path_planned_from = self._requested_from
            self.path_version += 1
            self.plan_failures = 0
            self.last_plan_error = ""
            self.plan_pending = False
        except Exception as error:
            self._plan_failed(f"planner result failed: {error}")

    def close(self) -> None:
        self.action_client.destroy()
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def _validate_path_geometry(
    mission_start: tuple[float, float, float],
    planned_from_pose: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
    path_points: tuple[tuple[float, float], ...],
) -> Optional[str]:
    if len(path_points) < 2:
        return "planner path has fewer than two poses"
    if not all(
        abs(point[0] - mission_start[0]) <= MISSION_MAX_ABS_X_M
        and abs(point[1] - mission_start[1]) <= MISSION_MAX_ABS_Y_M
        for point in path_points
    ):
        return "planner path leaves the authorized mission envelope"
    start_snap = math.hypot(
        path_points[0][0] - planned_from_pose[0],
        path_points[0][1] - planned_from_pose[1],
    )
    if start_snap > 0.15:
        return f"planner path starts {start_snap:.3f} m from current pose"
    endpoint_snap = math.hypot(
        path_points[-1][0] - goal_pose[0], path_points[-1][1] - goal_pose[1]
    )
    if endpoint_snap > 0.10:
        return f"planner endpoint is {endpoint_snap:.3f} m from route endpoint"
    return None


def _sample_record(
    elapsed_s: float,
    pose: tuple[float, float, float],
    command: TrackingCommand,
    source: NavigationSource,
    ages: dict[str, float],
) -> dict[str, Any]:
    return {
        "elapsed_s": elapsed_s,
        "map_pose": {"x": pose[0], "y": pose[1], "yaw": pose[2], "yaw_deg": math.degrees(pose[2])},
        "mode": command.mode,
        "command": {"vx": command.vx_mps, "vy": 0.0, "omega": command.omega_rad_s},
        "heading_error_deg": math.degrees(command.heading_error_rad),
        "goal_distance_m": command.goal_distance_m,
        "remaining_path_m": command.remaining_path_m,
        "cross_track_m": command.cross_track_m,
        "lookahead": {"x": command.lookahead[0], "y": command.lookahead[1]},
        "path_version": source.path_version,
        "path_age_s": time.monotonic() - source.path_received_at,
        "plan_pending": source.plan_pending,
        **ages,
    }


def execute_continuous_path(
    client: Any,
    source: NavigationSource,
    mission_start: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
    max_duration_s: float,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run one persistent command stream and stop once, at arrival or abort."""

    ready_deadline = monotonic() + INITIAL_READY_TIMEOUT_SECONDS
    initial_pose = None
    while monotonic() < ready_deadline:
        source.poll(0.05)
        now = monotonic()
        if not source.planning_ready(now) or not source.planner_available():
            continue
        try:
            initial_pose, _ = source.current_map_pose(now)
        except SafetyAbort:
            continue
        if not source.path_points:
            source.request_plan(initial_pose)
            continue
        break
    if initial_pose is None or not source.path_points:
        raise SafetyAbort(
            "initial navigation gate timed out: "
            f"ready={source.planning_ready(monotonic())}, "
            f"planner={source.planner_available()}, path_error={source.last_plan_error}"
        )
    path_failure = _validate_path_geometry(
        mission_start,
        source.path_planned_from or initial_pose,
        goal_pose,
        source.path_points,
    )
    if path_failure is not None:
        raise SafetyAbort(path_failure)
    initial_path_snap = math.hypot(
        source.path_points[0][0] - initial_pose[0],
        source.path_points[0][1] - initial_pose[1],
    )
    if initial_path_snap > 0.15:
        raise SafetyAbort(
            f"reviewed/planner path starts {initial_path_snap:.3f} m from live pose"
        )

    base.require_running_fsm(client)
    started = monotonic()
    deadline = started + max_duration_s
    next_send = started
    next_replan = started + REPLAN_PERIOD_SECONDS
    next_fsm_check = started
    previous = (0.0, 0.0, 0.0)
    # Treat mission start as an alignment phase.  The rotate-state exit
    # threshold is 10 degrees, so translation cannot begin with a larger
    # initial error even though an already-tracking robot may tolerate up to
    # the 25-degree rotate-entry threshold before pausing.
    previous_mode = "rotate"
    arrival_started: Optional[float] = None
    best_goal_distance = math.inf
    progress_watchdog = TranslationProgressWatchdog()
    command_count = 0
    last_path_version = source.path_version
    trace["initial_map_pose"] = {"x": initial_pose[0], "y": initial_pose[1], "yaw": initial_pose[2]}

    try:
        while monotonic() < deadline:
            source.poll(0.0)
            now = monotonic()
            if not source.planning_ready(now):
                raise SafetyAbort("planning health gate became false or stale")
            pose, ages = source.current_map_pose(now)
            if now - source.path_received_at > PATH_STALE_SECONDS:
                raise SafetyAbort(
                    f"last valid planner path stale for {now - source.path_received_at:.2f} s"
                )
            if source.plan_failures >= MAX_PLAN_FAILURES:
                raise SafetyAbort(
                    f"planner failed {source.plan_failures} consecutive times: {source.last_plan_error}"
                )
            if source.path_version != last_path_version:
                path_failure = _validate_path_geometry(
                    mission_start,
                    source.path_planned_from or pose,
                    goal_pose,
                    source.path_points,
                )
                if path_failure is not None:
                    raise SafetyAbort(path_failure)
                trace.setdefault("path_updates", []).append(
                    {
                        "elapsed_s": now - started,
                        "version": source.path_version,
                        "point_count": len(source.path_points),
                    }
                )
                last_path_version = source.path_version
            if now >= next_replan:
                source.request_plan(pose)
                next_replan = now + REPLAN_PERIOD_SECONDS
            if now >= next_fsm_check:
                fsm_id, fsm_mode = base.require_running_fsm(client)
                trace.setdefault("fsm_samples", []).append(
                    {"elapsed_s": now - started, "fsm_id": fsm_id, "fsm_mode": fsm_mode}
                )
                next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS

            command = tracking_command(
                pose,
                goal_pose,
                source.path_points,
                previous_command=previous,
                previous_mode=previous_mode,
                dt_s=COMMAND_PERIOD_SECONDS,
                lookahead_m=LOOKAHEAD_M,
            )
            if command.cross_track_m > MAX_PATH_CROSS_TRACK_M:
                raise SafetyAbort(
                    f"path cross-track error {command.cross_track_m:.3f} m exceeds "
                    f"{MAX_PATH_CROSS_TRACK_M:.2f} m"
                )
            best_goal_distance = min(best_goal_distance, command.goal_distance_m)
            stalled = progress_watchdog.evaluate(
                now,
                command.mode,
                command.goal_distance_m,
            )
            if stalled:
                trace["stall_event"] = {
                    "elapsed_s": now - started,
                    "mode": command.mode,
                    "goal_distance_m": command.goal_distance_m,
                    "anchor_distance_m": progress_watchdog.anchor_distance,
                    "active_translation_s": progress_watchdog.age_s(now),
                    "minimum_active_speed_mps": STALL_MIN_ACTIVE_SPEED_MPS,
                    "next_command_was_sent": False,
                }
                raise SafetyAbort(
                    "stalled after accumulated active track/reverse command time: "
                    f"less than {STALL_IMPROVEMENT_M:.3f} m goal progress in "
                    f"{STALL_WINDOW_SECONDS:.1f} active s"
                )
            if command.mode == "arrived":
                if arrival_started is None:
                    arrival_started = now
                velocity = (0.0, 0.0, 0.0)
                if now - arrival_started >= ARRIVAL_HOLD_SECONDS:
                    trace["final_map_pose"] = {
                        "x": pose[0], "y": pose[1], "yaw": pose[2], "yaw_deg": math.degrees(pose[2])
                    }
                    return {
                        "status": "success",
                        "reason": "goal position and yaw tolerance held at final endpoint",
                        "goal_distance_m": command.goal_distance_m,
                        "yaw_error_rad": command.heading_error_rad,
                        "command_count": command_count,
                    }
            else:
                arrival_started = None
                velocity = (command.vx_mps, 0.0, command.omega_rad_s)

            # The guard is deliberately after trajectory generation but before
            # every Unitree RPC.  It uses exact-time sensor geometry in the
            # local odom/base frames, so RTAB map corrections cannot hide a
            # newly observed chair on an otherwise valid old path.
            try:
                collision_guard = source.collision_guard(
                    now,
                    velocity[0],
                    velocity[2],
                    previous[0],
                    previous[2],
                )
            except SafetyAbort:
                trace["collision_stop_event"] = {
                    "elapsed_s": now - started,
                    **source.last_collision_guard,
                    "next_command_was_sent": False,
                }
                raise

            base.walk_safety._rpc_code(
                client.SetVelocity(*velocity, WATCHDOG_SECONDS),
                f"continuous path request {command_count + 1}",
            )
            command_count += 1
            progress_watchdog.mark_sent(command.mode, command.vx_mps)
            trace["samples"].append(
                _sample_record(now - started, pose, command, source, ages)
            )
            trace["samples"][-1]["collision_guard"] = collision_guard
            trace["samples"][-1]["active_translation_no_progress_s"] = (
                progress_watchdog.age_s(now)
            )
            previous = velocity
            previous_mode = command.mode
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)
        raise SafetyAbort(
            f"mission timeout after {max_duration_s:.1f} s; best goal distance "
            f"{best_goal_distance:.3f} m"
        )
    finally:
        # This is the only planned stop in a successful mission.  Safety
        # failures also arrive here immediately.
        base.planar.send_zero_burst(client, sleep=sleep)
        stopped_at = monotonic()
        trace["post_stop_samples"] = []
        while monotonic() - stopped_at < POST_STOP_OBSERVE_SECONDS:
            source.poll(0.05)
            try:
                pose, ages = source.current_map_pose(monotonic())
            except SafetyAbort:
                break
            trace["post_stop_samples"].append(
                {
                    "elapsed_s": monotonic() - stopped_at,
                    "map_pose": {"x": pose[0], "y": pose[1], "yaw": pose[2]},
                    **ages,
                }
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(base.DEFAULT_SDK_ROOT))
    parser.add_argument("--mission-start-x", type=float, required=True)
    parser.add_argument("--mission-start-y", type=float, required=True)
    parser.add_argument("--mission-start-yaw", type=float, required=True)
    parser.add_argument("--goal-x", type=float, required=True)
    parser.add_argument("--goal-y", type=float, required=True)
    parser.add_argument("--goal-yaw", type=float, required=True)
    parser.add_argument("--max-duration", type=float, default=90.0)
    parser.add_argument(
        "--initial-plan",
        help="immutable reviewed dashboard path used before background replanning",
    )
    parser.add_argument("--output")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feet-loaded", action="store_true")
    parser.add_argument("--harness", action="store_true")
    parser.add_argument("--clear-area", action="store_true")
    parser.add_argument("--operator-ready", action="store_true")
    parser.add_argument(
        "--require-fused-obstacle-guard",
        action="store_true",
        help="require exact-time MID-360 plus RGB-D swept-footprint clearance",
    )
    parser.add_argument("--confirmation", default="")
    return parser


def _new_trace(
    args: argparse.Namespace,
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    duration: float,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "scope": "supervised_continuous_nav2_path",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "ended_at_utc": None,
        "status": "starting",
        "reason": "",
        "interface": args.interface,
        "mission_start": {"x": start[0], "y": start[1], "yaw": start[2]},
        "goal": {"x": goal[0], "y": goal[1], "yaw": goal[2]},
        "max_duration_s": duration,
        "topics": {"odom": ODOM_TOPIC, "ready": READY_TOPIC, "planner": ACTION_NAME},
        "required_state": {"fsm_id": REQUIRED_FSM_ID, "fsm_mode": REQUIRED_START_MODE},
        "policy": {
            "control_hz": CONTROL_HZ,
            "lookahead_m": LOOKAHEAD_M,
            "max_forward_mps": MAX_FORWARD_MPS,
            "max_reverse_mps": MAX_REVERSE_MPS,
            "min_track_forward_mps": MIN_TRACK_FORWARD_MPS,
            "max_track_omega_rad_s": MAX_TRACK_OMEGA_RAD_S,
            "max_rotate_omega_rad_s": MAX_ROTATE_OMEGA_RAD_S,
            "max_final_yaw_omega_rad_s": MAX_FINAL_YAW_OMEGA_RAD_S,
            "linear_accel_limit_mps2": LINEAR_ACCEL_LIMIT_MPS2,
            "angular_accel_limit_rad_s2": ANGULAR_ACCEL_LIMIT_RAD_S2,
            "goal_position_tolerance_m": GOAL_POSITION_TOLERANCE_M,
            "goal_yaw_tolerance_deg": math.degrees(GOAL_YAW_TOLERANCE_RAD),
            "rotate_enter_threshold_deg": math.degrees(
                ROTATE_IN_PLACE_ENTER_THRESHOLD_RAD
            ),
            "rotate_exit_threshold_deg": math.degrees(
                ROTATE_IN_PLACE_EXIT_THRESHOLD_RAD
            ),
            "final_yaw_blend_distance_m": FINAL_YAW_BLEND_DISTANCE_M,
            "final_yaw_blend_max_delta_deg": math.degrees(
                FINAL_YAW_BLEND_MAX_DELTA_RAD
            ),
            "final_yaw_position_exit_m": FINAL_YAW_POSITION_EXIT_M,
            "lateral_velocity_enabled": False,
            "background_replan_period_s": REPLAN_PERIOD_SECONDS,
            "planned_intermediate_stops": 0,
            "reverse_enter_distance_m": REVERSE_ENTER_DISTANCE_M,
            "reverse_exit_distance_m": REVERSE_EXIT_DISTANCE_M,
            "reverse_enter_heading_deg": math.degrees(REVERSE_ENTER_HEADING_RAD),
            "reverse_exit_heading_deg": math.degrees(REVERSE_EXIT_HEADING_RAD),
            "reverse_enter_remaining_path_m": REVERSE_ENTER_REMAINING_PATH_M,
            "reverse_exit_remaining_path_m": REVERSE_EXIT_REMAINING_PATH_M,
            "reverse_enter_cross_track_m": REVERSE_ENTER_CROSS_TRACK_M,
            "reverse_exit_cross_track_m": REVERSE_EXIT_CROSS_TRACK_M,
            "stall_window_active_translation_s": STALL_WINDOW_SECONDS,
            "stall_improvement_m": STALL_IMPROVEMENT_M,
            "stall_min_active_speed_mps": STALL_MIN_ACTIVE_SPEED_MPS,
            "stall_max_sample_interval_s": STALL_MAX_SAMPLE_INTERVAL_SECONDS,
            "odom_receive_stale_seconds": ODOM_RECEIVE_STALE_SECONDS,
            "odom_header_stale_seconds": ODOM_HEADER_STALE_SECONDS,
            "path_stale_seconds": PATH_STALE_SECONDS,
            "map_correction_policy": {
                "action": "fail closed; stop and require a new path",
                "warning_step_xy_m": 0.03,
                "warning_step_yaw_deg": 1.0,
                "stop_step_xy_m": 0.05,
                "stop_step_yaw_deg": 3.0,
                "stop_rate_xy_mps": 0.10,
                "stop_rate_yaw_deg_s": 5.0,
                "qualification": "provisional; stationary/rotate/translate validation required",
            },
            "local_collision_guard": {
                "required": bool(args.require_fused_obstacle_guard),
                "sources": {
                    name: dict(config) for name, config in COLLISION_SOURCES.items()
                },
                "frame": BASE_FRAME,
                "fixed_frame": ODOM_FRAME,
                "height_band_m": [0.08, 1.70],
                "semantics": "either source blocks; missing/stale/malformed data blocks",
                "qualification": "provisional shadow/static-obstacle qualification required",
            },
        },
        "samples": [],
        "path_updates": [],
        "fsm_samples": [],
    }


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    start_raw = (args.mission_start_x, args.mission_start_y, args.mission_start_yaw)
    goal_raw = (args.goal_x, args.goal_y, args.goal_yaw)
    try:
        start, goal, duration = validate_mission_request(
            start_raw, goal_raw, args.max_duration
        )
        trace_path = _resolve_trace_path(args.output)
        reviewed_plan = None
        if args.initial_plan:
            reviewed_plan = load_reviewed_plan(args.initial_plan, start, goal)
    except (OSError, ValueError, FileExistsError) as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 continuous Nav2 path-follower plan")
    print(f"  map start: ({start[0]:+.3f}, {start[1]:+.3f}, {math.degrees(start[2]):+.1f} deg)")
    print(f"  map goal:  ({goal[0]:+.3f}, {goal[1]:+.3f}, {math.degrees(goal[2]):+.1f} deg)")
    print(
        f"  control: {CONTROL_HZ:.0f} Hz, "
        f"{-MAX_REVERSE_MPS:.2f} <= vx <= {MAX_FORWARD_MPS:.2f}, "
        f"vy=0, omega<= {MAX_ROTATE_OMEGA_RAD_S:.2f}"
    )
    print("  replanning: background; last valid path remains active; no planned intermediate stops")
    print(f"  trace: {trace_path}")
    if not args.execute:
        if reviewed_plan is not None and reviewed_plan.staging:
            print(
                "  reviewed route: STAGING / NON-TERMINAL; reaching it is a "
                "mandatory stop, never mission completion"
            )
        print("[DRY RUN] No ROS/SDK import, DDS participant, trace, or robot command occurred.")
        return 0

    if reviewed_plan is None:
        print(
            "[REFUSED] physical execution requires --initial-plan with a valid "
            "reviewed-plan v2 terminal action result"
        )
        return 2

    if not reviewed_plan.terminal or reviewed_plan.staging:
        print(
            "[REFUSED] reviewed plan ends at a non-terminal staging endpoint; "
            "this controller must never report it as mission completion"
        )
        return 2

    if not ROLLING_HORIZON_EXECUTION_RELEASED:
        print(
            "[REFUSED] physical execution is locked: the generation-bound "
            "rolling-horizon supervisor is not integrated/released in this "
            "controller"
        )
        return 2

    required = {
        "--feet-loaded": args.feet_loaded,
        "--harness": args.harness,
        "--clear-area": args.clear_area,
        "--operator-ready": args.operator_ready,
        "--require-fused-obstacle-guard": args.require_fused_obstacle_guard,
    }
    missing = [name for name, present in required.items() if not present]
    if missing:
        print("[REFUSED] missing execute attestations: " + ", ".join(missing))
        return 2
    if args.confirmation != CONFIRMATION:
        print(f"[REFUSED] provide --confirmation '{CONFIRMATION}'")
        return 2

    trace = _new_trace(args, start, goal, duration)
    source = None
    exit_code = 3

    def _interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        base.planar.validate_interface(args.interface)
        sdk_root = base.planar.resolve_sdk_root(args.sdk_root)
        _configure_local_ros_environment()
        with base.CommandOwnerLock(tool_name="g1_continuous_path_follower"):
            initial_path = reviewed_plan.points if reviewed_plan else ()
            initial_planned_from = reviewed_plan.planned_from if reviewed_plan else None
            source = NavigationSource(
                goal,
                initial_path=initial_path,
                initial_path_planned_from=initial_planned_from,
            )
            if reviewed_plan:
                trace["reviewed_initial_plan"] = {
                    "path": str(reviewed_plan.path),
                    "schema_version": REVIEWED_PLAN_SCHEMA_VERSION,
                    "terminal": reviewed_plan.terminal,
                    "route_endpoint": {
                        "x": reviewed_plan.route_endpoint[0],
                        "y": reviewed_plan.route_endpoint[1],
                        "yaw": reviewed_plan.route_endpoint[2],
                    },
                    "point_count": len(initial_path),
                }
            sdk = base.planar.load_sdk(sdk_root)
            print(f"Verified SDK import: {sdk['origin']}")
            sdk["ChannelFactoryInitialize"](0, args.interface)
            client = sdk["LocoClient"]()
            client.SetTimeout(base.planar.RPC_TIMEOUT_SECONDS)
            client.Init()
            fsm_id, fsm_mode = base.require_running_fsm(client)
            print(f"Verified start state: FSM {fsm_id}, fsm_mode {fsm_mode}")
            result = execute_continuous_path(
                client, source, start, goal, duration, trace
            )
            trace["status"] = result["status"]
            trace["reason"] = result["reason"]
            print(
                f"[COMPLETE] {result['reason']}; remaining "
                f"{result['goal_distance_m']:.3f} m"
            )
            exit_code = 0
    except KeyboardInterrupt:
        trace["status"] = "interrupted"
        trace["reason"] = "SIGINT/SIGTERM or keyboard interruption"
        print("[INTERRUPTED] final zero burst attempted; watchdog is 0.25 s")
        exit_code = 130
    except Exception as error:
        trace["status"] = "aborted"
        trace["reason"] = str(error)
        print(f"[ABORTED] {error}")
        exit_code = 3
    finally:
        if source is not None:
            source.close()
        signal.signal(signal.SIGTERM, previous_sigterm)
        trace["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            _write_trace(trace_path, trace)
            print(f"Trace: {trace_path}")
        except Exception as error:
            print(f"[TRACE ERROR] {error}")
            if exit_code == 0:
                exit_code = 3
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
