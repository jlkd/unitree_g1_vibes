#!/usr/bin/env python3
"""Settled rotate-then-advance relative-goal follower for a supervised G1.

This is the second local navigation gate.  It latches one short body-relative
target in ``odom_lio`` and deliberately avoids lateral velocity.  From every
robust settled endpoint it chooses exactly one action:

    yaw-only pulse -> stop -> settle -> remeasure
    forward pulse  -> stop -> settle -> remeasure

The heading is always recomputed from the current FAST-LIO pose to the fixed
target.  The controller does not accept a map click or a Nav2 path yet; its
purpose is to qualify the rotate-and-advance primitive needed by a later
map-waypoint executor without depending on repeatable strafing on a compliant
mat.

It never changes FSM, commands lateral velocity, imports arm/waist/low-level
control, or starts a planner.  Execution requires exact FSM 501/fsm_mode 0,
fresh single-publisher ``odom_lio -> base_footprint`` feedback, four physical
attestations, an exact confirmation token, a cooperative command-owner lock,
and a non-overwriting JSON trace.  Once the command phase begins, every exit
attempts five final zero-velocity requests.  Each velocity request carries the
factory service's 250 ms watchdog.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import time
from typing import Any, Callable, Optional

import g1_receding_relative_goal_follower as receding


base = receding.base
planar = receding.planar
walk_safety = receding.walk_safety

SafetyAbort = base.SafetyAbort
Pose2D = base.Pose2D
GoalGeometry = base.GoalGeometry

ODOM_TOPIC = base.ODOM_TOPIC
ODOM_FRAME = base.ODOM_FRAME
BASE_FRAME = base.BASE_FRAME
WATCHDOG_SECONDS = base.WATCHDOG_SECONDS
COMMAND_HZ = base.COMMAND_HZ
COMMAND_PERIOD_SECONDS = base.COMMAND_PERIOD_SECONDS
FSM_CHECK_PERIOD_SECONDS = base.FSM_CHECK_PERIOD_SECONDS

# One local waypoint remains inside the previously tested 30 cm envelope.
MAX_GOAL_DISTANCE_M = 0.30
GOAL_TOLERANCE_M = 0.10
MAX_INITIAL_BEARING_RAD = math.radians(45.0)

# The signed 0.25 rad/s yaw command is inside the already exercised bounded
# planar probe's 0.30 rad/s cap.  A pulse is followed by a complete settle;
# yaw and forward velocity are never combined.
TURN_RATE_RAD_S = 0.25
MIN_TURN_PULSE_SECONDS = 0.35
MAX_TURN_PULSE_SECONDS = 1.00
TURN_PROPORTIONAL_FRACTION = 0.75
HEADING_ACTION_THRESHOLD_RAD = math.radians(8.0)

FORWARD_SPEED_MPS = 0.20
MIN_FORWARD_PULSE_SECONDS = 0.35
MAX_FORWARD_PULSE_SECONDS = 0.75

SETTLE_MIN_SECONDS = receding.SETTLE_MIN_SECONDS
SETTLE_MAX_SECONDS = receding.SETTLE_MAX_SECONDS
SETTLE_WINDOW_SECONDS = receding.SETTLE_WINDOW_SECONDS

DEFAULT_MAX_DURATION_SECONDS = 75.0
MAX_TOTAL_DURATION_SECONDS = 90.0
DEFAULT_MAX_ACTIONS = 10
MAX_ACTIONS = 12

GEOFENCE_RADIUS_M = 0.65
MAX_ROUTE_DEVIATION_M = 0.30
MAX_REMAINING_REGRESSION_M = 0.10
MAX_SETTLED_TRAVEL_M = 0.90
MAX_CUMULATIVE_SETTLED_YAW_RAD = math.radians(180.0)
MAX_TURN_TRANSLATION_M = 0.12
MAX_TURN_SETTLED_YAW_RAD = math.radians(35.0)
MAX_ADVANCE_SETTLED_TRANSLATION_M = 0.25
MAX_ADVANCE_SETTLED_YAW_RAD = math.radians(20.0)

MIN_ADVANCE_PROGRESS_M = 0.010
MIN_TURN_PROGRESS_RAD = math.radians(2.0)
MAX_CONSECUTIVE_NO_PROGRESS_ACTIONS = 3

DEFAULT_FORWARD_M = 0.25
DEFAULT_LEFT_M = 0.10
CONFIRMATION = "G1 ROTATE ADVANCE RELATIVE GOAL"
DEFAULT_SDK_ROOT = base.DEFAULT_SDK_ROOT
DEFAULT_TRACE_DIR = base.DEFAULT_TRACE_DIR


@dataclass(frozen=True)
class HeadingMetrics:
    remaining_m: float
    desired_heading_rad: float
    heading_error_rad: float
    displacement_m: float
    cross_track_m: float


def validate_request(
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    max_actions: int,
) -> tuple[float, float, float, int]:
    """Validate the first rotate-and-advance live envelope."""

    forward = float(forward_m)
    left = float(left_m)
    duration = float(max_duration_s)
    if isinstance(max_actions, bool):
        raise ValueError("--max-actions must be an integer")
    actions = int(max_actions)
    if actions != max_actions:
        raise ValueError("--max-actions must be an integer")
    if not all(math.isfinite(value) for value in (forward, left, duration)):
        raise ValueError("goal and duration values must be finite")
    distance = math.hypot(forward, left)
    if not GOAL_TOLERANCE_M < distance <= MAX_GOAL_DISTANCE_M:
        raise ValueError(
            f"goal distance must be in "
            f"({GOAL_TOLERANCE_M:.2f}, {MAX_GOAL_DISTANCE_M:.2f}] m"
        )
    if forward <= 0.0:
        raise ValueError("--forward must be positive for the first rotate-and-advance gate")
    bearing = math.atan2(left, forward)
    if abs(bearing) > MAX_INITIAL_BEARING_RAD:
        raise ValueError(
            f"initial goal bearing must be within "
            f"+/-{math.degrees(MAX_INITIAL_BEARING_RAD):.0f} degrees"
        )
    if not 0.0 < duration <= MAX_TOTAL_DURATION_SECONDS:
        raise ValueError(
            f"--max-duration must be in (0, {MAX_TOTAL_DURATION_SECONDS:.1f}] seconds"
        )
    if not 1 <= actions <= MAX_ACTIONS:
        raise ValueError(f"--max-actions must be in [1, {MAX_ACTIONS}]")
    return forward, left, duration, actions


def heading_metrics(goal: GoalGeometry, pose: Pose2D) -> HeadingMetrics:
    """Compute current heading-to-target and fixed-route geometry."""

    dx = goal.target_x - pose.x
    dy = goal.target_y - pose.y
    remaining = math.hypot(dx, dy)
    desired = pose.yaw if remaining < 1.0e-9 else math.atan2(dy, dx)
    from_start_x = pose.x - goal.start.x
    from_start_y = pose.y - goal.start.y
    cross_track = abs(
        -goal.direction_y * from_start_x + goal.direction_x * from_start_y
    )
    return HeadingMetrics(
        remaining_m=remaining,
        desired_heading_rad=base.wrap_angle(desired),
        heading_error_rad=base.wrap_angle(desired - pose.yaw),
        displacement_m=math.hypot(from_start_x, from_start_y),
        cross_track_m=cross_track,
    )


def select_action(
    metrics: HeadingMetrics,
) -> tuple[str, str, tuple[float, float, float], float]:
    """Choose one signed yaw-only or forward-only pulse."""

    values = asdict(metrics).values()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("heading metrics must be finite")
    if metrics.remaining_m <= GOAL_TOLERANCE_M:
        return "none", "inside goal tolerance", (0.0, 0.0, 0.0), 0.0
    heading_error = metrics.heading_error_rad
    if abs(heading_error) > HEADING_ACTION_THRESHOLD_RAD:
        duration = min(
            MAX_TURN_PULSE_SECONDS,
            max(
                MIN_TURN_PULSE_SECONDS,
                abs(heading_error)
                / TURN_RATE_RAD_S
                * TURN_PROPORTIONAL_FRACTION,
            ),
        )
        command = (0.0, 0.0, math.copysign(TURN_RATE_RAD_S, heading_error))
        return "turn", "heading error above threshold", command, duration

    desired_travel = max(0.0, metrics.remaining_m - GOAL_TOLERANCE_M)
    duration = min(
        MAX_FORWARD_PULSE_SECONDS,
        max(MIN_FORWARD_PULSE_SECONDS, desired_travel / FORWARD_SPEED_MPS),
    )
    return (
        "advance",
        "heading aligned to target",
        (FORWARD_SPEED_MPS, 0.0, 0.0),
        duration,
    )


def _metrics_record(metrics: Optional[HeadingMetrics]) -> Optional[dict[str, float]]:
    return None if metrics is None else asdict(metrics)


def _record_safety_event(
    trace: dict[str, Any],
    *,
    phase: str,
    action_index: int,
    message: str,
    pose: Pose2D,
    metrics: Optional[HeadingMetrics],
) -> None:
    trace.setdefault("safety_events", []).append(
        {
            "phase": phase,
            "action_index": action_index,
            "message": message,
            "pose": receding._pose_record(pose),
            "metrics": _metrics_record(metrics),
        }
    )


def _guard_geometry(
    goal: GoalGeometry,
    pose: Pose2D,
    trace: dict[str, Any],
    *,
    phase: str,
    action_index: int,
) -> HeadingMetrics:
    metrics = heading_metrics(goal, pose)
    message: Optional[str] = None
    if metrics.displacement_m > GEOFENCE_RADIUS_M:
        message = f"geofence exceeded: {metrics.displacement_m:.3f} m from start"
    elif metrics.cross_track_m > MAX_ROUTE_DEVIATION_M:
        message = f"hard route-deviation limit exceeded: {metrics.cross_track_m:.3f} m"
    elif metrics.remaining_m > goal.distance_m + MAX_REMAINING_REGRESSION_M:
        message = f"goal error diverged to {metrics.remaining_m:.3f} m"
    if message is not None:
        _record_safety_event(
            trace,
            phase=phase,
            action_index=action_index,
            message=message,
            pose=pose,
            metrics=metrics,
        )
        raise SafetyAbort(message)
    return metrics


def _trace_sample(
    trace: dict[str, Any],
    *,
    phase: str,
    operation_started: float,
    now: float,
    pose: Pose2D,
    metrics: Optional[HeadingMetrics],
    command: tuple[float, float, float],
    action_index: int,
    decision_eligible: bool,
) -> None:
    trace["samples"].append(
        {
            "elapsed_s": now - operation_started,
            "phase": phase,
            "action_index": action_index,
            "decision_eligible": decision_eligible,
            "pose": receding._pose_record(pose),
            "metrics": _metrics_record(metrics),
            "command": {
                "vx": command[0],
                "vy": command[1],
                "omega": command[2],
            },
        }
    )


def _zero_and_wait_for_settle(
    client: Any,
    source: Any,
    *,
    goal: Optional[GoalGeometry],
    action_index: int,
    phase: str,
    operation_started: float,
    deadline: float,
    trace: dict[str, Any],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[Pose2D, Optional[HeadingMetrics], dict[str, float], int]:
    """Hold zero until the whole final pose window is stable."""

    phase_started = monotonic()
    phase_deadline = min(deadline, phase_started + SETTLE_MAX_SECONDS)
    next_send = phase_started
    next_fsm_check = phase_started
    history: list[tuple[float, Pose2D]] = []
    last_sequence = -1
    zero_count = 0

    while monotonic() < phase_deadline:
        source.poll(0.0)
        now = monotonic()
        pose = receding._fresh_pose(source, now)
        metrics = (
            None
            if goal is None
            else _guard_geometry(
                goal,
                pose,
                trace,
                phase=phase,
                action_index=action_index,
            )
        )
        if now >= next_fsm_check:
            base.require_running_fsm(client)
            next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS
        if pose.sequence != last_sequence:
            last_sequence = pose.sequence
            history.append((now, pose))
            history = [
                entry for entry in history if entry[0] >= now - SETTLE_MAX_SECONDS
            ]

        walk_safety._rpc_code(
            client.SetVelocity(0.0, 0.0, 0.0, WATCHDOG_SECONDS),
            f"{phase} zero request {zero_count + 1}",
        )
        zero_count += 1
        _trace_sample(
            trace,
            phase=phase,
            operation_started=operation_started,
            now=now,
            pose=pose,
            metrics=metrics,
            command=(0.0, 0.0, 0.0),
            action_index=action_index,
            decision_eligible=False,
        )

        stable, settled_pose, stability = receding.robust_settled_endpoint(
            history, now
        )
        if (
            now - phase_started >= SETTLE_MIN_SECONDS
            and stable
            and settled_pose is not None
            and stability is not None
        ):
            settled_metrics = (
                None
                if goal is None
                else _guard_geometry(
                    goal,
                    settled_pose,
                    trace,
                    phase=f"{phase}_evaluation",
                    action_index=action_index,
                )
            )
            _trace_sample(
                trace,
                phase=f"{phase}_evaluation",
                operation_started=operation_started,
                now=now,
                pose=settled_pose,
                metrics=settled_metrics,
                command=(0.0, 0.0, 0.0),
                action_index=action_index,
                decision_eligible=goal is not None,
            )
            return settled_pose, settled_metrics, stability, zero_count

        next_send += COMMAND_PERIOD_SECONDS
        delay = min(next_send, phase_deadline) - monotonic()
        if delay > 0.0:
            sleep(delay)

    if monotonic() >= deadline:
        raise SafetyAbort("total-duration deadline reached while settling")
    raise SafetyAbort(
        f"odometry did not form a stable cluster within {SETTLE_MAX_SECONDS:.2f} s "
        f"after action {action_index}"
    )


def _run_motion_pulse(
    client: Any,
    source: Any,
    *,
    goal: GoalGeometry,
    action_index: int,
    action_kind: str,
    command: tuple[float, float, float],
    duration_s: float,
    operation_started: float,
    deadline: float,
    trace: dict[str, Any],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
) -> int:
    """Send one forward-only or yaw-only pulse with continuous guards."""

    vx, vy, omega = command
    if vy != 0.0:
        raise SafetyAbort("internal policy attempted lateral velocity")
    if action_kind == "turn":
        valid = vx == 0.0 and omega != 0.0
    elif action_kind == "advance":
        valid = vx > 0.0 and omega == 0.0
    else:
        valid = False
    if not valid:
        raise SafetyAbort("internal policy attempted a mixed or invalid pulse")

    started = monotonic()
    pulse_deadline = min(deadline, started + duration_s)
    command_limit = math.ceil(duration_s * COMMAND_HZ)
    next_send = started
    next_fsm_check = started
    command_count = 0
    while command_count < command_limit and monotonic() < pulse_deadline:
        source.poll(0.0)
        now = monotonic()
        pose = receding._fresh_pose(source, now)
        metrics = _guard_geometry(
            goal,
            pose,
            trace,
            phase="motion_pulse",
            action_index=action_index,
        )
        if now >= next_fsm_check:
            base.require_running_fsm(client)
            next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS
        walk_safety._rpc_code(
            client.SetVelocity(vx, vy, omega, WATCHDOG_SECONDS),
            f"rotate-advance action {action_index} request {command_count + 1}",
        )
        command_count += 1
        _trace_sample(
            trace,
            phase="motion_pulse",
            operation_started=operation_started,
            now=now,
            pose=pose,
            metrics=metrics,
            command=command,
            action_index=action_index,
            decision_eligible=False,
        )
        next_send += COMMAND_PERIOD_SECONDS
        delay = min(next_send, pulse_deadline) - monotonic()
        if delay > 0.0:
            sleep(delay)
    if monotonic() >= deadline and monotonic() < started + duration_s:
        raise SafetyAbort("total-duration deadline reached during motion pulse")
    return command_count


def _settled_delta(first: Pose2D, second: Pose2D) -> tuple[float, float]:
    return (
        math.hypot(second.x - first.x, second.y - first.y),
        abs(base.wrap_angle(second.yaw - first.yaw)),
    )


def _persist_endpoint(
    trace: dict[str, Any],
    pose: Pose2D,
    metrics: HeadingMetrics,
    *,
    action_count: int,
    motion_count: int,
    zero_count: int,
    settled_travel_m: float,
    settled_yaw_rad: float,
) -> None:
    trace["final_pose"] = receding._pose_record(pose)
    trace["final_metrics"] = asdict(metrics)
    trace["action_count"] = action_count
    trace["motion_command_count"] = motion_count
    trace["zero_command_count"] = zero_count
    trace["cumulative_settled_travel_m"] = settled_travel_m
    trace["cumulative_settled_yaw_rad"] = settled_yaw_rad
    trace["cumulative_settled_yaw_deg"] = math.degrees(settled_yaw_rad)


def execute_rotate_advance_goal(
    client: Any,
    source: Any,
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    max_actions: int,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute settled rotate/advance actions with final-stop cleanup."""

    forward, left, duration, action_limit = validate_request(
        forward_m, left_m, max_duration_s, max_actions
    )
    base._wait_for_initial_odom(source, monotonic=monotonic)
    planar.require_stationary_fsm(client)
    operation_started = monotonic()
    deadline = operation_started + duration
    motion_count = 0
    zero_count = 0
    cumulative_settled_travel = 0.0
    cumulative_settled_yaw = 0.0
    no_progress_actions = 0
    primary_error: Optional[BaseException] = None

    try:
        zero_count += planar.STOP_REPETITIONS
        planar.send_zero_burst(client, sleep=sleep)
        planar.require_stationary_fsm(client)
        start, _, initial_stability, count = _zero_and_wait_for_settle(
            client,
            source,
            goal=None,
            action_index=0,
            phase="initial_settle",
            operation_started=operation_started,
            deadline=deadline,
            trace=trace,
            monotonic=monotonic,
            sleep=sleep,
        )
        zero_count += count
        goal = base.latch_goal(start, forward, left)
        trace["start_pose"] = receding._pose_record(start)
        trace["initial_stability"] = initial_stability
        trace["goal_odom"] = {
            "x": goal.target_x,
            "y": goal.target_y,
            "initial_bearing_rad": math.atan2(left, forward),
            "initial_bearing_deg": math.degrees(math.atan2(left, forward)),
        }
        trace["target_latched_once"] = True

        settled_pose = start
        best_remaining = goal.distance_m
        records: list[dict[str, Any]] = trace["actions"]

        for action_index in range(1, action_limit + 1):
            if monotonic() >= deadline:
                raise SafetyAbort("total-duration deadline reached before next action")
            metrics = _guard_geometry(
                goal,
                settled_pose,
                trace,
                phase="settled_decision",
                action_index=action_index,
            )
            if metrics.remaining_m <= GOAL_TOLERANCE_M:
                _persist_endpoint(
                    trace,
                    settled_pose,
                    metrics,
                    action_count=action_index - 1,
                    motion_count=motion_count,
                    zero_count=zero_count,
                    settled_travel_m=cumulative_settled_travel,
                    settled_yaw_rad=cumulative_settled_yaw,
                )
                return {
                    "status": "success",
                    "reason": "goal tolerance satisfied at a robust settled endpoint",
                    "final_pose": settled_pose,
                    "final_metrics": metrics,
                    "action_count": action_index - 1,
                }

            kind, reason, command, pulse_duration = select_action(metrics)
            record: dict[str, Any] = {
                "action_index": action_index,
                "action_kind": kind,
                "decision_reason": reason,
                "started_from_pose": receding._pose_record(settled_pose),
                "started_from_metrics": asdict(metrics),
                "command": {
                    "vx": command[0],
                    "vy": command[1],
                    "omega": command[2],
                },
                "duration_s": pulse_duration,
            }
            records.append(record)
            sent = _run_motion_pulse(
                client,
                source,
                goal=goal,
                action_index=action_index,
                action_kind=kind,
                command=command,
                duration_s=pulse_duration,
                operation_started=operation_started,
                deadline=deadline,
                trace=trace,
                monotonic=monotonic,
                sleep=sleep,
            )
            motion_count += sent
            record["motion_command_count"] = sent

            zero_count += planar.STOP_REPETITIONS
            planar.send_zero_burst(client, sleep=sleep)
            next_pose, next_metrics, stability, count = _zero_and_wait_for_settle(
                client,
                source,
                goal=goal,
                action_index=action_index,
                phase="post_action_settle",
                operation_started=operation_started,
                deadline=deadline,
                trace=trace,
                monotonic=monotonic,
                sleep=sleep,
            )
            zero_count += count
            assert next_metrics is not None

            settled_translation, settled_yaw = _settled_delta(
                settled_pose, next_pose
            )
            cumulative_settled_travel += settled_translation
            cumulative_settled_yaw += settled_yaw
            record["settled_pose"] = receding._pose_record(next_pose)
            record["settled_metrics"] = asdict(next_metrics)
            record["stability"] = stability
            record["settled_translation_m"] = settled_translation
            record["settled_yaw_rad"] = settled_yaw
            record["settled_yaw_deg"] = math.degrees(settled_yaw)
            record["cumulative_settled_travel_m"] = cumulative_settled_travel
            record["cumulative_settled_yaw_deg"] = math.degrees(
                cumulative_settled_yaw
            )
            _persist_endpoint(
                trace,
                next_pose,
                next_metrics,
                action_count=action_index,
                motion_count=motion_count,
                zero_count=zero_count,
                settled_travel_m=cumulative_settled_travel,
                settled_yaw_rad=cumulative_settled_yaw,
            )

            message: Optional[str] = None
            if cumulative_settled_travel > MAX_SETTLED_TRAVEL_M:
                message = (
                    f"settled travel budget exceeded: "
                    f"{cumulative_settled_travel:.3f} m"
                )
            elif cumulative_settled_yaw > MAX_CUMULATIVE_SETTLED_YAW_RAD:
                message = (
                    f"settled yaw budget exceeded: "
                    f"{math.degrees(cumulative_settled_yaw):.1f} deg"
                )
            elif kind == "turn" and settled_translation > MAX_TURN_TRANSLATION_M:
                message = (
                    f"turn translated {settled_translation:.3f} m; "
                    f"limit is {MAX_TURN_TRANSLATION_M:.2f} m"
                )
            elif kind == "turn" and settled_yaw > MAX_TURN_SETTLED_YAW_RAD:
                message = (
                    f"turn changed yaw {math.degrees(settled_yaw):.1f} deg; "
                    f"limit is {math.degrees(MAX_TURN_SETTLED_YAW_RAD):.0f} deg"
                )
            elif kind == "advance" and settled_translation > MAX_ADVANCE_SETTLED_TRANSLATION_M:
                message = (
                    f"advance translated {settled_translation:.3f} m; "
                    f"limit is {MAX_ADVANCE_SETTLED_TRANSLATION_M:.2f} m"
                )
            elif kind == "advance" and settled_yaw > MAX_ADVANCE_SETTLED_YAW_RAD:
                message = (
                    f"advance changed yaw {math.degrees(settled_yaw):.1f} deg; "
                    f"limit is {math.degrees(MAX_ADVANCE_SETTLED_YAW_RAD):.0f} deg"
                )
            elif next_metrics.remaining_m > best_remaining + MAX_REMAINING_REGRESSION_M:
                message = (
                    f"settled goal error regressed to {next_metrics.remaining_m:.3f} m; "
                    f"best was {best_remaining:.3f} m"
                )
            if message is not None:
                _record_safety_event(
                    trace,
                    phase="post_action_settle_evaluation",
                    action_index=action_index,
                    message=message,
                    pose=next_pose,
                    metrics=next_metrics,
                )
                raise SafetyAbort(message)

            if kind == "turn":
                effective_progress = (
                    abs(metrics.heading_error_rad)
                    - abs(next_metrics.heading_error_rad)
                )
                progress_threshold = MIN_TURN_PROGRESS_RAD
                progress_units = "rad"
            else:
                effective_progress = (
                    metrics.remaining_m - next_metrics.remaining_m
                )
                progress_threshold = MIN_ADVANCE_PROGRESS_M
                progress_units = "m"
            record["effective_progress"] = effective_progress
            record["effective_progress_units"] = progress_units
            best_remaining = min(best_remaining, next_metrics.remaining_m)
            record["best_remaining_m"] = best_remaining

            if effective_progress < progress_threshold:
                no_progress_actions += 1
            else:
                no_progress_actions = 0
            record["consecutive_no_progress_actions"] = no_progress_actions
            if (
                next_metrics.remaining_m > GOAL_TOLERANCE_M
                and no_progress_actions >= MAX_CONSECUTIVE_NO_PROGRESS_ACTIONS
            ):
                raise SafetyAbort(
                    f"stalled across {no_progress_actions} settled actions"
                )

            settled_pose = next_pose
            if next_metrics.remaining_m <= GOAL_TOLERANCE_M:
                return {
                    "status": "success",
                    "reason": "goal tolerance satisfied at a robust settled endpoint",
                    "final_pose": next_pose,
                    "final_metrics": next_metrics,
                    "action_count": action_index,
                }

        final_metrics = heading_metrics(goal, settled_pose)
        _persist_endpoint(
            trace,
            settled_pose,
            final_metrics,
            action_count=len(records),
            motion_count=motion_count,
            zero_count=zero_count,
            settled_travel_m=cumulative_settled_travel,
            settled_yaw_rad=cumulative_settled_yaw,
        )
        raise SafetyAbort(
            f"action limit {action_limit} reached with "
            f"{final_metrics.remaining_m:.3f} m remaining"
        )
    except BaseException as error:
        primary_error = error
        raise
    finally:
        trace["final_zero_attempts"] = planar.STOP_REPETITIONS
        try:
            planar.send_zero_burst(client, sleep=sleep)
        except Exception as cleanup_error:
            trace.setdefault("cleanup_errors", []).append(str(cleanup_error))
            if primary_error is None:
                raise


def _default_trace_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return DEFAULT_TRACE_DIR / f"rotate_advance_goal_{stamp}_pid{os.getpid()}.json"


def _resolve_trace_path(value: Optional[str]) -> Path:
    path = _default_trace_path() if not value else Path(value).expanduser()
    path = path.resolve(strict=False)
    if path.suffix.lower() != ".json":
        raise ValueError("--output must end in .json")
    if path.exists():
        raise FileExistsError(f"refusing existing trace: {path}")
    return path


def _new_trace(
    args: argparse.Namespace,
    forward: float,
    left: float,
    duration: float,
    actions: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "scope": "supervised_rotate_advance_relative_goal_odom_lio",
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
        "max_actions": actions,
        "thresholds": {
            "goal_tolerance_m": GOAL_TOLERANCE_M,
            "heading_action_threshold_deg": math.degrees(
                HEADING_ACTION_THRESHOLD_RAD
            ),
            "turn_rate_rad_s": TURN_RATE_RAD_S,
            "turn_pulse_s": [MIN_TURN_PULSE_SECONDS, MAX_TURN_PULSE_SECONDS],
            "forward_speed_mps": FORWARD_SPEED_MPS,
            "forward_pulse_s": [
                MIN_FORWARD_PULSE_SECONDS,
                MAX_FORWARD_PULSE_SECONDS,
            ],
            "settle_min_s": SETTLE_MIN_SECONDS,
            "settle_max_s": SETTLE_MAX_SECONDS,
            "settle_window_s": SETTLE_WINDOW_SECONDS,
            "geofence_radius_m": GEOFENCE_RADIUS_M,
            "hard_route_deviation_m": MAX_ROUTE_DEVIATION_M,
            "max_settled_travel_m": MAX_SETTLED_TRAVEL_M,
            "max_cumulative_settled_yaw_deg": math.degrees(
                MAX_CUMULATIVE_SETTLED_YAW_RAD
            ),
            "firmware_watchdog_s": WATCHDOG_SECONDS,
        },
        "required_start_state": {"fsm_id": 501, "fsm_mode": 0},
        "allowed_running_modes": list(base.ALLOWED_RUNNING_MODES),
        "target_frame": ODOM_FRAME,
        "target_latched_once": False,
        "lateral_velocity_commanded": False,
        "mixed_turn_translation_commanded": False,
        "map_goal_supported": False,
        "obstacle_avoidance_supported": False,
        "mode_transition_requested": False,
        "actions": [],
        "samples": [],
        "safety_events": [],
        "cleanup_errors": [],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--forward", type=float, default=DEFAULT_FORWARD_M)
    parser.add_argument("--left", type=float, default=DEFAULT_LEFT_M)
    parser.add_argument(
        "--max-duration", type=float, default=DEFAULT_MAX_DURATION_SECONDS
    )
    parser.add_argument("--max-actions", type=int, default=DEFAULT_MAX_ACTIONS)
    parser.add_argument("--output")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feet-loaded", action="store_true")
    parser.add_argument("--harness", action="store_true")
    parser.add_argument("--clear-area", action="store_true")
    parser.add_argument("--operator-ready", action="store_true")
    parser.add_argument("--confirmation", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        forward, left, duration, actions = validate_request(
            args.forward, args.left, args.max_duration, args.max_actions
        )
        trace_path = _resolve_trace_path(args.output)
    except (ValueError, FileExistsError) as error:
        print(f"[INVALID] {error}")
        return 2

    bearing = math.degrees(math.atan2(left, forward))
    print("G1 rotate-then-advance relative-goal plan")
    print(
        f"  target: forward {forward:+.3f} m, left {left:+.3f} m "
        f"(bearing {bearing:+.1f} deg)"
    )
    print(f"  feedback: {ODOM_TOPIC}, exact {ODOM_FRAME} -> {BASE_FRAME}")
    print("  policy: signed yaw-only pulse OR forward-only pulse, stop, settle, replan")
    print(
        f"  bounds: <= {actions} actions, <= {duration:.1f} s, "
        f"goal tolerance {GOAL_TOLERANCE_M:.2f} m"
    )
    print("  lateral command: disabled; mixed turn/translation: disabled")
    print("  FSM transition: none; map goal: none; obstacle avoidance: none")
    print(f"  trace: {trace_path}")
    if not args.execute:
        print("[DRY RUN] No ROS/SDK import, DDS participant, lock, file, or command occurred.")
        return 0

    attestations = {
        "--feet-loaded": args.feet_loaded,
        "--harness": args.harness,
        "--clear-area": args.clear_area,
        "--operator-ready": args.operator_ready,
    }
    missing = [name for name, present in attestations.items() if not present]
    if missing:
        print("[REFUSED] missing execute attestations: " + ", ".join(missing))
        return 2
    if args.confirmation != CONFIRMATION:
        print(f"[REFUSED] provide --confirmation '{CONFIRMATION}'")
        return 2

    trace = _new_trace(args, forward, left, duration, actions)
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
        base._configure_local_ros_environment()
        with base.CommandOwnerLock(tool_name="g1_rotate_advance_goal_follower"):
            source = base.RosOdomSource("g1_rotate_advance_goal_follower")
            sdk = planar.load_sdk(sdk_root)
            print(f"Verified SDK import: {sdk['origin']}")
            sdk["ChannelFactoryInitialize"](0, args.interface)
            client = sdk["LocoClient"]()
            client.SetTimeout(planar.RPC_TIMEOUT_SECONDS)
            client.Init()
            start_state = planar.require_stationary_fsm(client)
            print(f"Verified start state: FSM {start_state[0]}, fsm_mode {start_state[1]}")
            result = execute_rotate_advance_goal(
                client,
                source,
                forward,
                left,
                duration,
                actions,
                trace,
            )
            trace["status"] = result["status"]
            trace["reason"] = result["reason"]
            print(
                f"[COMPLETE] {result['reason']}; actions "
                f"{result['action_count']}; remaining "
                f"{result['final_metrics'].remaining_m:.3f} m"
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
            try:
                source.close()
            except Exception as error:
                trace.setdefault("cleanup_errors", []).append(
                    f"odometry source close failed: {error}"
                )
                print(f"[CLEANUP ERROR] odometry source close failed: {error}")
                if exit_code == 0:
                    exit_code = 3
        trace["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            base._write_trace(trace_path, trace)
            print(f"Trace written: {trace_path}")
        except Exception as error:
            print(f"[TRACE ERROR] {error}")
            if exit_code == 0:
                exit_code = 3
        signal.signal(signal.SIGTERM, previous_sigterm)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
