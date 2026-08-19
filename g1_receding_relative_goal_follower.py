#!/usr/bin/env python3
"""Settled-endpoint, receding relative-goal follower for a supervised G1.

This experimental controller addresses compliant-floor gait drift without
calibrating a velocity pulse as a fixed distance.  It latches one short target
in ``odom_lio`` after an initial stable observation.  Every correction is then
strictly phased:

    one body-axis pulse -> redundant zero burst -> measured settle -> replan

If the robot has departed from the original route, the next settled decision
prioritizes the body-frame lateral error before commanding more longitudinal
travel.  This is the material difference from
``g1_pulsed_relative_goal_probe.py``.  The target is never relatched.

The first version deliberately commands no yaw.  It is a local, relative
``odom_lio`` gate only: it does not accept RTAB-Map goals, Nav2 paths, or
obstacle data.  It never changes FSM, waist, arm, or low-level motor state.
Execution requires exact FSM 501/fsm_mode 0 at start, four current physical
attestations, a cooperative command-owner lock, an exact confirmation token,
fresh single-publisher FAST-LIO odometry, and a non-overwriting JSON trace.
After the command phase begins, all exits attempt five final zero-velocity
requests; every request carries the factory locomotion service's 250 ms
watchdog.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import statistics
import time
from typing import Any, Callable, Optional

import g1_bounded_planar_probe as planar
import g1_bounded_walk_smoke as walk_safety
import g1_relative_goal_probe as base


SafetyAbort = base.SafetyAbort
Pose2D = base.Pose2D
GoalGeometry = base.GoalGeometry
ControlMetrics = base.ControlMetrics

ODOM_TOPIC = base.ODOM_TOPIC
ODOM_FRAME = base.ODOM_FRAME
BASE_FRAME = base.BASE_FRAME
LOCAL_ROS_DOMAIN = base.LOCAL_ROS_DOMAIN
RMW_IMPLEMENTATION = base.RMW_IMPLEMENTATION

MAX_GOAL_DISTANCE_M = base.MAX_GOAL_DISTANCE_M
GOAL_TOLERANCE_M = base.GOAL_TOLERANCE_M
ODOM_STALE_SECONDS = base.ODOM_STALE_SECONDS
GEOFENCE_RADIUS_M = base.GEOFENCE_RADIUS_M
MAX_ROUTE_DEVIATION_M = base.MAX_CROSS_TRACK_M
MAX_YAW_DRIFT_RAD = base.MAX_YAW_DRIFT_RAD
MAX_DIVERGENCE_M = base.MAX_DIVERGENCE_M
FSM_CHECK_PERIOD_SECONDS = base.FSM_CHECK_PERIOD_SECONDS
ALLOWED_RUNNING_MODES = base.ALLOWED_RUNNING_MODES

COMMAND_HZ = base.COMMAND_HZ
COMMAND_PERIOD_SECONDS = base.COMMAND_PERIOD_SECONDS
WATCHDOG_SECONDS = base.WATCHDOG_SECONDS

# Live gait-entry values.  Commands remain exactly one translational body axis
# at a time.  The old 0.429 s result was a diagonal command; this follower uses
# a slightly shorter, pure lateral correction floor so a 3--5 cm route error
# is not predictably overshot by an 11 cm nominal pulse.  If that pure-axis
# floor does not enter the gait on hardware, the no-progress gate stops it.
LONGITUDINAL_SPEED_MPS = 0.20
LATERAL_SPEED_MPS = 0.15
MIN_LONGITUDINAL_PULSE_SECONDS = 0.35
MIN_LATERAL_PULSE_SECONDS = 0.40
DEFAULT_MAX_PULSE_SECONDS = 0.75
MAX_PULSE_SECONDS = 0.90

# A route departure becomes a correction request well before the independent
# 15 cm hard corridor.  The latest forward trace had already accumulated 3.45
# cm at its first settled endpoint, then crossed 15 cm during the next x pulse.
ROUTE_CORRECTION_TRIGGER_M = 0.030
MIN_LATERAL_ERROR_FOR_ROUTE_CORRECTION_M = 0.020

SETTLE_MIN_SECONDS = 2.00
SETTLE_MAX_SECONDS = 5.00
SETTLE_WINDOW_SECONDS = 1.00
SETTLE_MIN_UNIQUE_SAMPLES = 5
SETTLE_MAX_RADIUS_M = 0.020
SETTLE_MAX_YAW_RAD = math.radians(2.0)

DEFAULT_MAX_DURATION_SECONDS = 45.0
MAX_TOTAL_DURATION_SECONDS = 60.0
DEFAULT_MAX_CORRECTIONS = 6
MAX_CORRECTIONS = 8
MIN_ACTION_PROGRESS_M = 0.010
MAX_CONSECUTIVE_NO_PROGRESS_ACTIONS = 3
MAX_SETTLED_TRAVEL_M = 0.75

CONFIRMATION = "G1 RECEDING RELATIVE GOAL"
DEFAULT_FORWARD_M = 0.25
DEFAULT_LEFT_M = 0.0
DEFAULT_SDK_ROOT = base.DEFAULT_SDK_ROOT
DEFAULT_TRACE_DIR = base.DEFAULT_TRACE_DIR


def validate_request(
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    pulse_seconds: float,
    max_corrections: int,
) -> tuple[float, float, float, float, int]:
    """Validate the complete first-stage execution envelope."""

    forward = float(forward_m)
    left = float(left_m)
    duration = float(max_duration_s)
    pulse = float(pulse_seconds)
    if isinstance(max_corrections, bool):
        raise ValueError("--max-corrections must be an integer")
    corrections = int(max_corrections)
    if corrections != max_corrections:
        raise ValueError("--max-corrections must be an integer")
    if not all(math.isfinite(value) for value in (forward, left, duration, pulse)):
        raise ValueError("goal and timing values must be finite")
    distance = math.hypot(forward, left)
    if not GOAL_TOLERANCE_M < distance <= MAX_GOAL_DISTANCE_M:
        raise ValueError(
            f"body-relative goal distance must be in "
            f"({GOAL_TOLERANCE_M:.2f}, {MAX_GOAL_DISTANCE_M:.2f}] m"
        )
    if abs(left) > 1.0e-9:
        raise ValueError(
            "--left must be exactly 0 for the first longitudinal route-recovery gate"
        )
    if not 0.0 < duration <= MAX_TOTAL_DURATION_SECONDS:
        raise ValueError(
            f"--max-duration must be in (0, {MAX_TOTAL_DURATION_SECONDS:.1f}] seconds"
        )
    if not MIN_LATERAL_PULSE_SECONDS <= pulse <= MAX_PULSE_SECONDS:
        raise ValueError(
            f"--pulse-seconds must be in "
            f"[{MIN_LATERAL_PULSE_SECONDS:.2f}, {MAX_PULSE_SECONDS:.2f}] seconds"
        )
    if not 1 <= corrections <= MAX_CORRECTIONS:
        raise ValueError(f"--max-corrections must be in [1, {MAX_CORRECTIONS}]")
    return forward, left, duration, pulse, corrections


def select_correction_axis(metrics: ControlMetrics) -> tuple[str, str]:
    """Choose one axis, prioritizing recoverable route departure."""

    values = (
        metrics.remaining_m,
        metrics.body_error_x_m,
        metrics.body_error_y_m,
        metrics.cross_track_m,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("goal metrics must be finite")
    if (
        metrics.cross_track_m >= ROUTE_CORRECTION_TRIGGER_M
        and abs(metrics.body_error_y_m) >= MIN_LATERAL_ERROR_FOR_ROUTE_CORRECTION_M
    ):
        return "y", "route-deviation priority"
    if abs(metrics.body_error_y_m) > abs(metrics.body_error_x_m):
        return "y", "dominant settled body error"
    return "x", "dominant settled body error"


def correction_command(
    metrics: ControlMetrics,
    configured_max_s: float,
) -> tuple[str, str, tuple[float, float, float], float]:
    """Create one non-zero, single-axis pulse from settled metrics."""

    if metrics.remaining_m <= GOAL_TOLERANCE_M:
        return "none", "inside goal tolerance", (0.0, 0.0, 0.0), 0.0
    axis, reason = select_correction_axis(metrics)
    error = metrics.body_error_x_m if axis == "x" else metrics.body_error_y_m
    if error == 0.0:
        raise SafetyAbort("selected correction axis has zero error")
    if axis == "x":
        speed = LONGITUDINAL_SPEED_MPS
        command = (math.copysign(speed, error), 0.0, 0.0)
        minimum = MIN_LONGITUDINAL_PULSE_SECONDS
    else:
        speed = LATERAL_SPEED_MPS
        command = (0.0, math.copysign(speed, error), 0.0)
        minimum = MIN_LATERAL_PULSE_SECONDS
    duration = min(configured_max_s, max(minimum, abs(error) / speed))
    return axis, reason, command, duration


def _pose_record(pose: Pose2D) -> dict[str, Any]:
    return base._pose_record(pose)


def _metrics_record(metrics: Optional[ControlMetrics]) -> Optional[dict[str, float]]:
    return None if metrics is None else asdict(metrics)


def _fresh_pose(source: Any, now: float) -> Pose2D:
    if source.fatal_error:
        raise SafetyAbort(f"invalid odometry: {source.fatal_error}")
    if source.publisher_count() != 1:
        raise SafetyAbort(f"{ODOM_TOPIC} publisher count changed from exactly one")
    pose = source.latest
    if pose is None or now - pose.received_at > ODOM_STALE_SECONDS:
        raise SafetyAbort(f"odometry stale for more than {ODOM_STALE_SECONDS:.2f} s")
    return pose


def _record_safety_event(
    trace: dict[str, Any],
    *,
    phase: str,
    action_index: int,
    message: str,
    pose: Pose2D,
    metrics: Optional[ControlMetrics],
) -> None:
    trace.setdefault("safety_events", []).append(
        {
            "phase": phase,
            "action_index": action_index,
            "message": message,
            "pose": _pose_record(pose),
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
) -> ControlMetrics:
    """Enforce hard workspace bounds while route error remains correctable."""

    metrics = base.control_metrics(goal, pose)
    message: Optional[str] = None
    if metrics.displacement_m > GEOFENCE_RADIUS_M:
        message = f"geofence exceeded: {metrics.displacement_m:.3f} m from start"
    elif metrics.cross_track_m > MAX_ROUTE_DEVIATION_M:
        message = f"hard route-deviation limit exceeded: {metrics.cross_track_m:.3f} m"
    elif metrics.yaw_drift_rad > MAX_YAW_DRIFT_RAD:
        message = f"yaw drift exceeded: {math.degrees(metrics.yaw_drift_rad):.1f} deg"
    elif metrics.remaining_m > goal.distance_m + MAX_DIVERGENCE_M:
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
    metrics: Optional[ControlMetrics],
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
            "pose": _pose_record(pose),
            "metrics": _metrics_record(metrics),
            "command": {
                "vx": command[0],
                "vy": command[1],
                "omega": command[2],
            },
        }
    )


def robust_settled_endpoint(
    history: list[tuple[float, Pose2D]],
    now: float,
) -> tuple[bool, Optional[Pose2D], Optional[dict[str, float]]]:
    """Bound the whole final window and return its robust center pose."""

    window = [entry for entry in history if entry[0] >= now - SETTLE_WINDOW_SECONDS]
    if len(window) < SETTLE_MIN_UNIQUE_SAMPLES:
        return False, None, None
    span = window[-1][0] - window[0][0]
    if span < SETTLE_WINDOW_SECONDS * 0.90:
        return False, None, None

    xs = [entry[1].x for entry in window]
    ys = [entry[1].y for entry in window]
    median_x = statistics.median(xs)
    median_y = statistics.median(ys)
    sine_mean = sum(math.sin(entry[1].yaw) for entry in window) / len(window)
    cosine_mean = sum(math.cos(entry[1].yaw) for entry in window) / len(window)
    if math.hypot(sine_mean, cosine_mean) < 1.0e-9:
        return False, None, None
    mean_yaw = math.atan2(sine_mean, cosine_mean)
    max_radius = max(
        math.hypot(entry[1].x - median_x, entry[1].y - median_y)
        for entry in window
    )
    max_yaw = max(abs(base.wrap_angle(entry[1].yaw - mean_yaw)) for entry in window)
    latest = window[-1][1]
    settled = Pose2D(
        x=median_x,
        y=median_y,
        yaw=mean_yaw,
        stamp_ns=latest.stamp_ns,
        received_at=latest.received_at,
        sequence=latest.sequence,
    )
    result = {
        "window_s": span,
        "unique_samples": len(window),
        "max_radius_from_median_m": max_radius,
        "max_yaw_from_mean_rad": max_yaw,
        "max_yaw_from_mean_deg": math.degrees(max_yaw),
    }
    stable = max_radius <= SETTLE_MAX_RADIUS_M and max_yaw <= SETTLE_MAX_YAW_RAD
    return stable, settled, result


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
) -> tuple[Pose2D, Optional[ControlMetrics], dict[str, float], int]:
    """Hold zero until all poses in the final window form a stable cluster."""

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
        pose = _fresh_pose(source, now)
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
            history = [entry for entry in history if entry[0] >= now - SETTLE_MAX_SECONDS]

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

        stable, settled_pose, stability = robust_settled_endpoint(history, now)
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
    command: tuple[float, float, float],
    duration_s: float,
    operation_started: float,
    deadline: float,
    trace: dict[str, Any],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
) -> int:
    """Send one open single-axis pulse while continuously applying guards."""

    nonzero_axes = sum(abs(value) > 0.0 for value in command)
    if nonzero_axes != 1 or command[2] != 0.0:
        raise SafetyAbort("internal policy attempted a non-single-axis or yaw pulse")
    started = monotonic()
    pulse_deadline = min(deadline, started + duration_s)
    command_limit = math.ceil(duration_s * COMMAND_HZ)
    next_send = started
    next_fsm_check = started
    command_count = 0
    while command_count < command_limit and monotonic() < pulse_deadline:
        source.poll(0.0)
        now = monotonic()
        pose = _fresh_pose(source, now)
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
            client.SetVelocity(*command, WATCHDOG_SECONDS),
            f"receding correction {action_index} request {command_count + 1}",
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


def _settled_distance(first: Pose2D, second: Pose2D) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def _guard_settled_regression(
    best_remaining_m: float,
    pose: Pose2D,
    metrics: ControlMetrics,
    trace: dict[str, Any],
    *,
    action_index: int,
) -> None:
    """Prevent route correction from silently undoing prior goal progress."""

    if metrics.remaining_m <= best_remaining_m + MAX_DIVERGENCE_M:
        return
    message = (
        f"settled goal error regressed to {metrics.remaining_m:.3f} m; "
        f"best was {best_remaining_m:.3f} m"
    )
    _record_safety_event(
        trace,
        phase="post_action_settle_evaluation",
        action_index=action_index,
        message=message,
        pose=pose,
        metrics=metrics,
    )
    raise SafetyAbort(message)


def execute_receding_goal(
    client: Any,
    source: Any,
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    pulse_seconds: float,
    max_corrections: int,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute pulse/settle/replan corrections and always attempt final stop."""

    forward, left, duration, pulse_max, correction_limit = validate_request(
        forward_m, left_m, max_duration_s, pulse_seconds, max_corrections
    )
    base._wait_for_initial_odom(source, monotonic=monotonic)
    planar.require_stationary_fsm(client)
    operation_started = monotonic()
    deadline = operation_started + duration
    motion_count = 0
    zero_count = 0
    cumulative_settled_travel = 0.0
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
        trace["start_pose"] = _pose_record(start)
        trace["initial_stability"] = initial_stability
        trace["goal_odom"] = {
            "x": goal.target_x,
            "y": goal.target_y,
            "yaw": goal.start.yaw,
            "yaw_deg": math.degrees(goal.start.yaw),
        }
        trace["target_latched_once"] = True

        settled_pose = start
        best_remaining = goal.distance_m
        action_records: list[dict[str, Any]] = trace["actions"]

        for action_index in range(1, correction_limit + 1):
            if monotonic() >= deadline:
                raise SafetyAbort("total-duration deadline reached before next correction")
            metrics = _guard_geometry(
                goal,
                settled_pose,
                trace,
                phase="settled_decision",
                action_index=action_index,
            )
            if metrics.remaining_m <= GOAL_TOLERANCE_M:
                return _success_result(
                    trace,
                    settled_pose,
                    metrics,
                    action_index - 1,
                    motion_count,
                    zero_count,
                    cumulative_settled_travel,
                )

            axis, reason, command, pulse_duration = correction_command(metrics, pulse_max)
            record: dict[str, Any] = {
                "action_index": action_index,
                "decision_reason": reason,
                "active_axis": axis,
                "started_from_pose": _pose_record(settled_pose),
                "started_from_metrics": asdict(metrics),
                "command": {"vx": command[0], "vy": command[1], "omega": 0.0},
                "duration_s": pulse_duration,
            }
            action_records.append(record)
            sent = _run_motion_pulse(
                client,
                source,
                goal=goal,
                action_index=action_index,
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

            leg = _settled_distance(settled_pose, next_pose)
            cumulative_settled_travel += leg
            record["settled_pose"] = _pose_record(next_pose)
            record["settled_metrics"] = asdict(next_metrics)
            record["stability"] = stability
            record["settled_leg_m"] = leg
            record["cumulative_settled_travel_m"] = cumulative_settled_travel
            trace["motion_command_count"] = motion_count
            trace["zero_command_count"] = zero_count
            trace["cumulative_settled_travel_m"] = cumulative_settled_travel

            if cumulative_settled_travel > MAX_SETTLED_TRAVEL_M:
                message = (
                    f"settled travel budget exceeded: {cumulative_settled_travel:.3f} m"
                )
                _record_safety_event(
                    trace,
                    phase="post_action_settle_evaluation",
                    action_index=action_index,
                    message=message,
                    pose=next_pose,
                    metrics=next_metrics,
                )
                raise SafetyAbort(message)

            _guard_settled_regression(
                best_remaining,
                next_pose,
                next_metrics,
                trace,
                action_index=action_index,
            )

            remaining_improvement = metrics.remaining_m - next_metrics.remaining_m
            route_improvement = metrics.cross_track_m - next_metrics.cross_track_m
            effective_progress = (
                max(remaining_improvement, route_improvement)
                if axis == "y"
                else remaining_improvement
            )
            record["remaining_improvement_m"] = remaining_improvement
            record["route_improvement_m"] = route_improvement
            record["effective_progress_m"] = effective_progress
            best_remaining = min(best_remaining, next_metrics.remaining_m)
            record["best_remaining_m"] = best_remaining

            if effective_progress < MIN_ACTION_PROGRESS_M:
                no_progress_actions += 1
            else:
                no_progress_actions = 0
            record["consecutive_no_progress_actions"] = no_progress_actions
            if (
                next_metrics.remaining_m > GOAL_TOLERANCE_M
                and no_progress_actions >= MAX_CONSECUTIVE_NO_PROGRESS_ACTIONS
            ):
                raise SafetyAbort(
                    f"stalled across {no_progress_actions} settled corrections: "
                    f"effective progress stayed below {MIN_ACTION_PROGRESS_M:.3f} m"
                )

            settled_pose = next_pose

            if next_metrics.remaining_m <= GOAL_TOLERANCE_M:
                return _success_result(
                    trace,
                    next_pose,
                    next_metrics,
                    action_index,
                    motion_count,
                    zero_count,
                    cumulative_settled_travel,
                )

        final_metrics = base.control_metrics(goal, settled_pose)
        # Preserve the last robust settled endpoint even when the bounded
        # action budget is exhausted.  Earlier live traces retained it inside
        # the final action record only, which made an otherwise useful abort
        # harder to compare with independent floor measurements.
        trace["final_pose"] = _pose_record(settled_pose)
        trace["final_metrics"] = asdict(final_metrics)
        trace["action_count"] = len(action_records)
        trace["motion_command_count"] = motion_count
        trace["zero_command_count"] = zero_count
        trace["cumulative_settled_travel_m"] = cumulative_settled_travel
        raise SafetyAbort(
            f"correction limit {correction_limit} reached with "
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


def _success_result(
    trace: dict[str, Any],
    pose: Pose2D,
    metrics: ControlMetrics,
    action_count: int,
    motion_count: int,
    zero_count: int,
    cumulative_settled_travel: float,
) -> dict[str, Any]:
    trace["final_pose"] = _pose_record(pose)
    trace["final_metrics"] = asdict(metrics)
    trace["action_count"] = action_count
    trace["motion_command_count"] = motion_count
    trace["zero_command_count"] = zero_count
    trace["cumulative_settled_travel_m"] = cumulative_settled_travel
    return {
        "status": "success",
        "reason": "goal tolerance satisfied at a robust settled endpoint",
        "action_count": action_count,
        "motion_command_count": motion_count,
        "zero_command_count": zero_count,
        "final_pose": pose,
        "final_metrics": metrics,
        "cumulative_settled_travel_m": cumulative_settled_travel,
    }


def _default_trace_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return DEFAULT_TRACE_DIR / f"receding_relative_goal_{stamp}_pid{os.getpid()}.json"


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
    pulse_seconds: float,
    corrections: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "scope": "supervised_receding_relative_goal_odom_lio",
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
        "max_corrections": corrections,
        "thresholds": {
            "longitudinal_speed_mps": LONGITUDINAL_SPEED_MPS,
            "lateral_speed_mps": LATERAL_SPEED_MPS,
            "configured_max_pulse_s": pulse_seconds,
            "route_correction_trigger_m": ROUTE_CORRECTION_TRIGGER_M,
            "min_lateral_error_for_route_correction_m": (
                MIN_LATERAL_ERROR_FOR_ROUTE_CORRECTION_M
            ),
            "goal_tolerance_m": GOAL_TOLERANCE_M,
            "hard_route_deviation_m": MAX_ROUTE_DEVIATION_M,
            "geofence_radius_m": GEOFENCE_RADIUS_M,
            "max_yaw_drift_deg": math.degrees(MAX_YAW_DRIFT_RAD),
            "max_divergence_m": MAX_DIVERGENCE_M,
            "settle_min_s": SETTLE_MIN_SECONDS,
            "settle_max_s": SETTLE_MAX_SECONDS,
            "settle_window_s": SETTLE_WINDOW_SECONDS,
            "settle_min_unique_samples": SETTLE_MIN_UNIQUE_SAMPLES,
            "settle_max_radius_m": SETTLE_MAX_RADIUS_M,
            "settle_max_yaw_deg": math.degrees(SETTLE_MAX_YAW_RAD),
            "max_settled_travel_m": MAX_SETTLED_TRAVEL_M,
            "max_no_progress_actions": MAX_CONSECUTIVE_NO_PROGRESS_ACTIONS,
            "firmware_watchdog_s": WATCHDOG_SECONDS,
        },
        "required_start_state": {"fsm_id": 501, "fsm_mode": 0},
        "allowed_running_modes": list(ALLOWED_RUNNING_MODES),
        "target_frame": ODOM_FRAME,
        "target_latched_once": False,
        "map_goal_supported": False,
        "obstacle_avoidance_supported": False,
        "omega_commanded": False,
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
    parser.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION_SECONDS)
    parser.add_argument("--pulse-seconds", type=float, default=DEFAULT_MAX_PULSE_SECONDS)
    parser.add_argument("--max-corrections", type=int, default=DEFAULT_MAX_CORRECTIONS)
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
        forward, left, duration, pulse_seconds, corrections = validate_request(
            args.forward,
            args.left,
            args.max_duration,
            args.pulse_seconds,
            args.max_corrections,
        )
        trace_path = _resolve_trace_path(args.output)
    except (ValueError, FileExistsError) as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 receding relative-goal follower plan")
    print(f"  fixed target: forward {forward:+.3f} m, left {left:+.3f} m in {ODOM_FRAME}")
    print(f"  feedback: {ODOM_TOPIC}, exact {ODOM_FRAME} -> {BASE_FRAME}")
    print(
        f"  policy: x/y single-axis pulse, zero, robust settle, replan; "
        f"route recovery starts at {ROUTE_CORRECTION_TRIGGER_M:.2f} m"
    )
    print(
        f"  bounds: <= {corrections} corrections, <= {duration:.1f} s, "
        f"hard route deviation {MAX_ROUTE_DEVIATION_M:.2f} m"
    )
    print("  yaw command: disabled; FSM transition: none; obstacle avoidance: none")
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

    trace = _new_trace(args, forward, left, duration, pulse_seconds, corrections)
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
        with base.CommandOwnerLock(tool_name="g1_receding_relative_goal_follower"):
            source = base.RosOdomSource("g1_receding_relative_goal_follower")
            sdk = planar.load_sdk(sdk_root)
            print(f"Verified SDK import: {sdk['origin']}")
            sdk["ChannelFactoryInitialize"](0, args.interface)
            client = sdk["LocoClient"]()
            client.SetTimeout(planar.RPC_TIMEOUT_SECONDS)
            client.Init()
            start_state = planar.require_stationary_fsm(client)
            print(f"Verified start state: FSM {start_state[0]}, fsm_mode {start_state[1]}")
            result = execute_receding_goal(
                client,
                source,
                forward,
                left,
                duration,
                pulse_seconds,
                corrections,
                trace,
            )
            trace["status"] = result["status"]
            trace["reason"] = result["reason"]
            print(
                f"[COMPLETE] {result['reason']}; corrections "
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
