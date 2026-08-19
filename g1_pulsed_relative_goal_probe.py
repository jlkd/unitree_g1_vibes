#!/usr/bin/env python3
"""Phase-aware, stop-and-observe relative-goal probe for a supervised G1.

This is an experimental successor to ``g1_relative_goal_probe.py``; it does
not change that controller's continuous-command semantics.  One short goal is
latched in the FAST-LIO odometry frame.  The robot then receives a bounded
single-axis motion pulse, a redundant zero-command burst, and a measured
settling interval.  Goal progress, the dominant error axis, and the next pulse
direction are decided only from a settled endpoint.  Odometry is still monitored during motion for
staleness, publisher changes, pose jumps, geofence, cross-track, and yaw-drift
safety conditions.

The live 2026-07-29 traces established 0.20 m/s as the forward/backward gait
entry speed; 0.10 m/s primarily produced balance sway.  FAST-LIO and Unitree
odometry agreed closely on differential displacement heading, while FAST-LIO
reported non-zero stationary path length.  Consequently this controller uses
settled endpoint displacement, never integrated path length.

Execution has no mode-transition, yaw, arm, waist, low-level motor, planner,
or obstacle-avoidance path.  It requires exact FSM 501/fsm_mode 0 at start,
the same physical attestations and cooperative command-owner lock as the
continuous probe, an exact confirmation token, and a non-overwriting JSON
trace.  Every request carries a 250 ms firmware watchdog and all exits attempt
a redundant zero-command burst.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import time
from typing import Any, Callable, Optional

import g1_bounded_planar_probe as planar
import g1_bounded_walk_smoke as walk_safety
import g1_relative_goal_probe as continuous


# Reuse the reviewed odometry contract and geometry implementation.  These
# imports are side-effect free; ROS and the Unitree SDK remain lazy execute-only
# dependencies.
SafetyAbort = continuous.SafetyAbort
Pose2D = continuous.Pose2D
GoalGeometry = continuous.GoalGeometry
ControlMetrics = continuous.ControlMetrics
ODOM_TOPIC = continuous.ODOM_TOPIC
ODOM_FRAME = continuous.ODOM_FRAME
BASE_FRAME = continuous.BASE_FRAME
LOCAL_ROS_DOMAIN = continuous.LOCAL_ROS_DOMAIN
RMW_IMPLEMENTATION = continuous.RMW_IMPLEMENTATION

MAX_GOAL_DISTANCE_M = continuous.MAX_GOAL_DISTANCE_M
GOAL_TOLERANCE_M = continuous.GOAL_TOLERANCE_M
GOAL_HOLD_SECONDS = continuous.GOAL_HOLD_SECONDS
ODOM_STALE_SECONDS = continuous.ODOM_STALE_SECONDS
MAX_POSE_JUMP_M = continuous.MAX_POSE_JUMP_M
MAX_YAW_JUMP_RAD = continuous.MAX_YAW_JUMP_RAD
GEOFENCE_RADIUS_M = continuous.GEOFENCE_RADIUS_M
MAX_CROSS_TRACK_M = continuous.MAX_CROSS_TRACK_M
MAX_YAW_DRIFT_RAD = continuous.MAX_YAW_DRIFT_RAD
MAX_DIVERGENCE_M = continuous.MAX_DIVERGENCE_M
FSM_CHECK_PERIOD_SECONDS = continuous.FSM_CHECK_PERIOD_SECONDS
INITIAL_ODOM_TIMEOUT_SECONDS = continuous.INITIAL_ODOM_TIMEOUT_SECONDS
ALLOWED_RUNNING_MODES = continuous.ALLOWED_RUNNING_MODES

COMMAND_HZ = continuous.COMMAND_HZ
COMMAND_PERIOD_SECONDS = continuous.COMMAND_PERIOD_SECONDS
WATCHDOG_SECONDS = continuous.WATCHDOG_SECONDS
REQUIRED_FSM_ID = continuous.REQUIRED_FSM_ID
REQUIRED_START_MODE = continuous.REQUIRED_START_MODE

# Verified gait-entry commands.  A pulse selects exactly one settled body-error
# axis: longitudinal is +/-0.20 m/s or lateral is +/-0.15 m/s.  Diagonal pulses
# are deliberately forbidden after the live backward run coupled a remaining
# longitudinal error into an ineffective short lateral correction.
PULSE_SPEED_MPS = 0.20
MAX_ABS_LATERAL_MPS = 0.15
MIN_PULSE_SECONDS = 0.35
MIN_LATERAL_PULSE_SECONDS = 0.75
MIN_CONFIGURED_PULSE_SECONDS = MIN_LATERAL_PULSE_SECONDS
MAX_PULSE_SECONDS = 0.90
DEFAULT_PULSE_SECONDS = 0.75

# Settling is endpoint based.  The live stop trace showed another 11--13 cm of
# motion after the first zero request and continued change through roughly two
# seconds.  The stationary dual-odometry capture then showed about 3 mm
# FAST-LIO endpoint drift despite 7.9 cm of integrated path noise in ten
# seconds.  A two-second minimum plus a 2 cm endpoint window over the final
# second rejects gait coast without confusing integrated path noise for motion.
SETTLE_MIN_SECONDS = 2.00
SETTLE_MAX_SECONDS = 3.50
SETTLE_STABILITY_WINDOW_SECONDS = 1.00
SETTLE_MAX_TRANSLATION_M = 0.020
SETTLE_MAX_YAW_RAD = math.radians(2.0)

MAX_TOTAL_DURATION_SECONDS = 20.0
DEFAULT_MAX_DURATION_SECONDS = 20.0
MAX_PULSES = 3
DEFAULT_MAX_PULSES = 3
MIN_PROGRESS_PER_PULSE_M = 0.010
MAX_CONSECUTIVE_NO_PROGRESS_PULSES = 2

CONFIRMATION = "G1 PULSED RELATIVE GOAL"
DEFAULT_FORWARD_M = 0.25
DEFAULT_LEFT_M = 0.0
DEFAULT_SDK_ROOT = continuous.DEFAULT_SDK_ROOT
DEFAULT_LOCK_PATH = continuous.DEFAULT_LOCK_PATH
DEFAULT_TRACE_DIR = continuous.DEFAULT_TRACE_DIR


def validate_request(
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    pulse_seconds: float,
    max_pulses: int,
) -> tuple[float, float, float, float, int]:
    """Validate the complete fixed Stage-1 pulsed-control envelope."""

    forward = float(forward_m)
    left = float(left_m)
    duration = float(max_duration_s)
    pulse = float(pulse_seconds)
    if isinstance(max_pulses, bool):
        raise ValueError("--max-pulses must be an integer")
    pulses = int(max_pulses)
    if pulses != max_pulses:
        raise ValueError("--max-pulses must be an integer")
    if not all(math.isfinite(value) for value in (forward, left, duration, pulse)):
        raise ValueError("goal and timing values must be finite")
    distance = math.hypot(forward, left)
    if not GOAL_TOLERANCE_M < distance <= MAX_GOAL_DISTANCE_M:
        raise ValueError(
            f"body-relative goal distance must be in "
            f"({GOAL_TOLERANCE_M:.2f}, {MAX_GOAL_DISTANCE_M:.2f}] m"
        )
    if not 0.0 < duration <= MAX_TOTAL_DURATION_SECONDS:
        raise ValueError(
            f"--max-duration must be in (0, {MAX_TOTAL_DURATION_SECONDS:.1f}] seconds"
        )
    if not MIN_CONFIGURED_PULSE_SECONDS <= pulse <= MAX_PULSE_SECONDS:
        raise ValueError(
            f"--pulse-seconds must be in "
            f"[{MIN_CONFIGURED_PULSE_SECONDS:.2f}, {MAX_PULSE_SECONDS:.2f}] seconds"
        )
    if not 1 <= pulses <= MAX_PULSES:
        raise ValueError(f"--max-pulses must be in [1, {MAX_PULSES}]")
    return forward, left, duration, pulse, pulses


def dominant_error_axis(metrics: ControlMetrics) -> str:
    """Choose one settled body-error axis; ties conservatively prefer x."""

    x_error = abs(float(metrics.body_error_x_m))
    y_error = abs(float(metrics.body_error_y_m))
    if not math.isfinite(x_error) or not math.isfinite(y_error):
        raise ValueError("body-frame goal error must be finite")
    return "x" if x_error >= y_error else "y"


def pulse_velocity(metrics: ControlMetrics) -> tuple[float, float, float]:
    """Return an exact single-axis command from one settled endpoint."""

    axis = dominant_error_axis(metrics)
    error = metrics.body_error_x_m if axis == "x" else metrics.body_error_y_m
    if error == 0.0:
        return 0.0, 0.0, 0.0
    if axis == "x":
        return math.copysign(PULSE_SPEED_MPS, error), 0.0, 0.0
    return 0.0, math.copysign(MAX_ABS_LATERAL_MPS, error), 0.0


def select_pulse_duration(
    metrics: ControlMetrics,
    configured_max_s: float,
) -> float:
    """Use the selected axis error/speed, with a proven lateral minimum."""

    if not math.isfinite(metrics.remaining_m) or metrics.remaining_m <= GOAL_TOLERANCE_M:
        return 0.0
    axis = dominant_error_axis(metrics)
    active_error = abs(
        metrics.body_error_x_m if axis == "x" else metrics.body_error_y_m
    )
    active_speed = PULSE_SPEED_MPS if axis == "x" else MAX_ABS_LATERAL_MPS
    minimum = MIN_PULSE_SECONDS if axis == "x" else MIN_LATERAL_PULSE_SECONDS
    # This decision is made once at the settled endpoint.  In particular, the
    # 0.75 s lateral minimum replaces the ineffective 0.429 s live pulse.
    nominal = active_error / active_speed
    return min(configured_max_s, max(minimum, nominal))


def _pose_record(pose: Pose2D) -> dict[str, Any]:
    return continuous._pose_record(pose)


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


def _guard_geometry(goal: GoalGeometry, pose: Pose2D) -> ControlMetrics:
    """Apply geometric safety bounds in every phase, including motion."""

    metrics = continuous.control_metrics(goal, pose)
    if metrics.displacement_m > GEOFENCE_RADIUS_M:
        raise SafetyAbort(f"geofence exceeded: {metrics.displacement_m:.3f} m from start")
    if metrics.cross_track_m > MAX_CROSS_TRACK_M:
        raise SafetyAbort(f"cross-track error exceeded: {metrics.cross_track_m:.3f} m")
    if metrics.yaw_drift_rad > MAX_YAW_DRIFT_RAD:
        raise SafetyAbort(
            f"yaw drift exceeded: {math.degrees(metrics.yaw_drift_rad):.1f} deg"
        )
    if metrics.remaining_m > goal.distance_m + MAX_DIVERGENCE_M:
        raise SafetyAbort(f"goal error diverged to {metrics.remaining_m:.3f} m")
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
    pulse_index: int,
    decision_eligible: bool,
) -> None:
    trace["samples"].append(
        {
            "elapsed_s": now - operation_started,
            "phase": phase,
            "pulse_index": pulse_index,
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


def _stable_endpoint(
    history: list[tuple[float, Pose2D]],
    now: float,
) -> tuple[bool, Optional[dict[str, float]]]:
    """Compare endpoints across the stability window, never path length."""

    candidates = [entry for entry in history if entry[0] <= now - SETTLE_STABILITY_WINDOW_SECONDS]
    if not candidates or not history:
        return False, None
    reference_time, reference = candidates[-1]
    latest_time, latest = history[-1]
    if latest_time - reference_time < SETTLE_STABILITY_WINDOW_SECONDS * 0.90:
        return False, None
    translation = math.hypot(latest.x - reference.x, latest.y - reference.y)
    yaw = abs(continuous.wrap_angle(latest.yaw - reference.yaw))
    result = {
        "window_s": latest_time - reference_time,
        "endpoint_translation_m": translation,
        "endpoint_yaw_rad": yaw,
        "endpoint_yaw_deg": math.degrees(yaw),
    }
    return translation <= SETTLE_MAX_TRANSLATION_M and yaw <= SETTLE_MAX_YAW_RAD, result


def _zero_and_wait_for_settle(
    client: Any,
    source: Any,
    *,
    goal: Optional[GoalGeometry],
    pulse_index: int,
    phase: str,
    operation_started: float,
    deadline: float,
    trace: dict[str, Any],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[Pose2D, Optional[ControlMetrics], dict[str, float], int]:
    """Send zero at 20 Hz until the measured endpoint is stable."""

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
        metrics = None if goal is None else _guard_geometry(goal, pose)
        if now >= next_fsm_check:
            continuous.require_running_fsm(client)
            next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS
        if pose.sequence != last_sequence:
            last_sequence = pose.sequence
            history.append((now, pose))
            # Retain only enough history for this bounded phase.
            history = [
                entry
                for entry in history
                if entry[0] >= now - SETTLE_MAX_SECONDS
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
            pulse_index=pulse_index,
            decision_eligible=False,
        )

        stable, stability = _stable_endpoint(history, now)
        if now - phase_started >= SETTLE_MIN_SECONDS and stable and stability is not None:
            final_pose = history[-1][1]
            final_metrics = None if goal is None else _guard_geometry(goal, final_pose)
            _trace_sample(
                trace,
                phase=f"{phase}_evaluation",
                operation_started=operation_started,
                now=now,
                pose=final_pose,
                metrics=final_metrics,
                command=(0.0, 0.0, 0.0),
                pulse_index=pulse_index,
                decision_eligible=goal is not None,
            )
            return final_pose, final_metrics, stability, zero_count

        next_send += COMMAND_PERIOD_SECONDS
        delay = min(next_send, phase_deadline) - monotonic()
        if delay > 0.0:
            sleep(delay)

    if monotonic() >= deadline:
        raise SafetyAbort("total-duration deadline reached while settling")
    raise SafetyAbort(
        f"odometry did not settle within {SETTLE_MAX_SECONDS:.2f} s after pulse {pulse_index}"
    )


def _run_motion_pulse(
    client: Any,
    source: Any,
    *,
    goal: GoalGeometry,
    pulse_index: int,
    command: tuple[float, float, float],
    duration_s: float,
    operation_started: float,
    deadline: float,
    trace: dict[str, Any],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
) -> int:
    """Run one open pulse; odometry may abort it but cannot steer it."""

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
        metrics = _guard_geometry(goal, pose)
        if now >= next_fsm_check:
            continuous.require_running_fsm(client)
            next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS
        walk_safety._rpc_code(
            client.SetVelocity(*command, WATCHDOG_SECONDS),
            f"motion pulse {pulse_index} request {command_count + 1}",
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
            pulse_index=pulse_index,
            decision_eligible=False,
        )
        next_send += COMMAND_PERIOD_SECONDS
        delay = min(next_send, pulse_deadline) - monotonic()
        if delay > 0.0:
            sleep(delay)
    if monotonic() >= deadline and monotonic() < started + duration_s:
        raise SafetyAbort("total-duration deadline reached during motion pulse")
    return command_count


def execute_pulsed_goal(
    client: Any,
    source: Any,
    forward_m: float,
    left_m: float,
    max_duration_s: float,
    pulse_seconds: float,
    max_pulses: int,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute bounded pulse/stop/settle phases and always send final zeros."""

    forward, left, max_duration, pulse_max, pulse_limit = validate_request(
        forward_m, left_m, max_duration_s, pulse_seconds, max_pulses
    )
    initial = continuous._wait_for_initial_odom(source, monotonic=monotonic)
    planar.require_stationary_fsm(client)
    operation_started = monotonic()
    deadline = operation_started + max_duration
    motion_command_count = 0
    zero_command_count = 0
    pulse_records: list[dict[str, Any]] = trace["pulses"]

    try:
        planar.send_zero_burst(client, sleep=sleep)
        zero_command_count += planar.STOP_REPETITIONS
        planar.require_stationary_fsm(client)

        start, _, initial_stability, count = _zero_and_wait_for_settle(
            client,
            source,
            goal=None,
            pulse_index=0,
            phase="initial_settle",
            operation_started=operation_started,
            deadline=deadline,
            trace=trace,
            monotonic=monotonic,
            sleep=sleep,
        )
        zero_command_count += count
        goal = continuous.latch_goal(start, forward, left)
        trace["start_pose"] = _pose_record(start)
        trace["initial_stability"] = initial_stability
        trace["goal_odom"] = {
            "x": goal.target_x,
            "y": goal.target_y,
            "yaw": goal.start.yaw,
            "yaw_deg": math.degrees(goal.start.yaw),
        }

        previous_remaining = goal.distance_m
        best_remaining = goal.distance_m
        no_progress_pulses = 0

        for pulse_index in range(1, pulse_limit + 1):
            now = monotonic()
            if now >= deadline:
                raise SafetyAbort("total-duration deadline reached before next pulse")
            pose = _fresh_pose(source, now)
            settled_metrics = _guard_geometry(goal, pose)
            if settled_metrics.remaining_m <= GOAL_TOLERANCE_M:
                trace["final_pose"] = _pose_record(pose)
                trace["final_metrics"] = asdict(settled_metrics)
                trace["pulse_count"] = pulse_index - 1
                trace["motion_command_count"] = motion_command_count
                trace["zero_command_count"] = zero_command_count
                return {
                    "status": "success",
                    "reason": "goal tolerance satisfied at a settled endpoint",
                    "pulse_count": pulse_index - 1,
                    "motion_command_count": motion_command_count,
                    "zero_command_count": zero_command_count,
                    "final_pose": pose,
                    "final_metrics": settled_metrics,
                }

            active_axis = dominant_error_axis(settled_metrics)
            active_axis_error = (
                settled_metrics.body_error_x_m
                if active_axis == "x"
                else settled_metrics.body_error_y_m
            )
            active_axis_speed = (
                PULSE_SPEED_MPS if active_axis == "x" else MAX_ABS_LATERAL_MPS
            )
            command = pulse_velocity(settled_metrics)
            duration = select_pulse_duration(settled_metrics, pulse_max)
            if duration <= 0.0 or command == (0.0, 0.0, 0.0):
                raise SafetyAbort("no non-zero pulse could be formed outside goal tolerance")
            record: dict[str, Any] = {
                "pulse_index": pulse_index,
                "started_from_pose": _pose_record(pose),
                "started_from_metrics": asdict(settled_metrics),
                "active_axis": active_axis,
                "active_axis_error_m": active_axis_error,
                "active_axis_speed_mps": active_axis_speed,
                "command": {"vx": command[0], "vy": command[1], "omega": 0.0},
                "duration_s": duration,
            }
            pulse_records.append(record)

            sent = _run_motion_pulse(
                client,
                source,
                goal=goal,
                pulse_index=pulse_index,
                command=command,
                duration_s=duration,
                operation_started=operation_started,
                deadline=deadline,
                trace=trace,
                monotonic=monotonic,
                sleep=sleep,
            )
            motion_command_count += sent
            record["motion_command_count"] = sent

            planar.send_zero_burst(client, sleep=sleep)
            zero_command_count += planar.STOP_REPETITIONS
            settled_pose, after_metrics, stability, count = _zero_and_wait_for_settle(
                client,
                source,
                goal=goal,
                pulse_index=pulse_index,
                phase="post_pulse_settle",
                operation_started=operation_started,
                deadline=deadline,
                trace=trace,
                monotonic=monotonic,
                sleep=sleep,
            )
            zero_command_count += count
            assert after_metrics is not None
            progress = previous_remaining - after_metrics.remaining_m
            record["settled_pose"] = _pose_record(settled_pose)
            record["settled_metrics"] = asdict(after_metrics)
            record["stability"] = stability
            record["settled_progress_m"] = progress

            if after_metrics.remaining_m > best_remaining + MAX_DIVERGENCE_M:
                raise SafetyAbort(
                    f"settled goal error diverged to {after_metrics.remaining_m:.3f} m"
                )
            best_remaining = min(best_remaining, after_metrics.remaining_m)
            if progress < MIN_PROGRESS_PER_PULSE_M:
                no_progress_pulses += 1
            else:
                no_progress_pulses = 0
            if (
                after_metrics.remaining_m > GOAL_TOLERANCE_M
                and no_progress_pulses >= MAX_CONSECUTIVE_NO_PROGRESS_PULSES
            ):
                raise SafetyAbort(
                    f"stalled across {no_progress_pulses} settled pulses: each improved "
                    f"less than {MIN_PROGRESS_PER_PULSE_M:.3f} m"
                )
            previous_remaining = after_metrics.remaining_m

            if after_metrics.remaining_m <= GOAL_TOLERANCE_M:
                trace["final_pose"] = _pose_record(settled_pose)
                trace["final_metrics"] = asdict(after_metrics)
                trace["pulse_count"] = pulse_index
                trace["motion_command_count"] = motion_command_count
                trace["zero_command_count"] = zero_command_count
                return {
                    "status": "success",
                    "reason": "goal tolerance satisfied at a settled endpoint",
                    "pulse_count": pulse_index,
                    "motion_command_count": motion_command_count,
                    "zero_command_count": zero_command_count,
                    "final_pose": settled_pose,
                    "final_metrics": after_metrics,
                }

        raise SafetyAbort(
            f"pulse limit {pulse_limit} reached with {previous_remaining:.3f} m remaining"
        )
    finally:
        planar.send_zero_burst(client, sleep=sleep)


def _default_trace_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return DEFAULT_TRACE_DIR / f"pulsed_relative_goal_{stamp}_pid{os.getpid()}.json"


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
    max_pulses: int,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "scope": "supervised_phase_aware_pulsed_relative_goal",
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
        "max_pulses": max_pulses,
        "thresholds": {
            "pulse_speed_mps": PULSE_SPEED_MPS,
            "max_abs_lateral_mps": MAX_ABS_LATERAL_MPS,
            "configured_max_pulse_s": pulse_seconds,
            "min_longitudinal_pulse_s": MIN_PULSE_SECONDS,
            "min_lateral_pulse_s": MIN_LATERAL_PULSE_SECONDS,
            "max_pulse_s": MAX_PULSE_SECONDS,
            "settle_min_s": SETTLE_MIN_SECONDS,
            "settle_max_s": SETTLE_MAX_SECONDS,
            "settle_stability_window_s": SETTLE_STABILITY_WINDOW_SECONDS,
            "settle_max_endpoint_translation_m": SETTLE_MAX_TRANSLATION_M,
            "settle_max_endpoint_yaw_deg": math.degrees(SETTLE_MAX_YAW_RAD),
            "goal_tolerance_m": GOAL_TOLERANCE_M,
            "goal_hold_s": GOAL_HOLD_SECONDS,
            "odom_stale_s": ODOM_STALE_SECONDS,
            "max_pose_jump_m": MAX_POSE_JUMP_M,
            "max_yaw_jump_deg": math.degrees(MAX_YAW_JUMP_RAD),
            "geofence_radius_m": GEOFENCE_RADIUS_M,
            "max_cross_track_m": MAX_CROSS_TRACK_M,
            "max_yaw_drift_deg": math.degrees(MAX_YAW_DRIFT_RAD),
            "max_divergence_m": MAX_DIVERGENCE_M,
            "min_progress_per_pulse_m": MIN_PROGRESS_PER_PULSE_M,
            "max_consecutive_no_progress_pulses": MAX_CONSECUTIVE_NO_PROGRESS_PULSES,
            "firmware_watchdog_s": WATCHDOG_SECONDS,
        },
        "required_start_state": {"fsm_id": 501, "fsm_mode": 0},
        "allowed_running_modes": list(ALLOWED_RUNNING_MODES),
        "phase_policy": {
            "goal_decisions_only_at_settled_endpoints": True,
            "one_dominant_error_axis_per_pulse": True,
            "diagonal_pulses_allowed": False,
            "continuous_motion_safety_monitoring": True,
            "uses_integrated_odom_path_length": False,
        },
        "omega_commanded": False,
        "mode_transition_requested": False,
        "pulses": [],
        "samples": [],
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
    parser.add_argument("--pulse-seconds", type=float, default=DEFAULT_PULSE_SECONDS)
    parser.add_argument("--max-pulses", type=int, default=DEFAULT_MAX_PULSES)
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
        forward, left, duration, pulse_seconds, max_pulses = validate_request(
            args.forward,
            args.left,
            args.max_duration,
            args.pulse_seconds,
            args.max_pulses,
        )
        trace_path = _resolve_trace_path(args.output)
    except (ValueError, FileExistsError) as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 phase-aware pulsed relative-goal plan")
    print(f"  body goal: forward {forward:+.3f} m, left {left:+.3f} m")
    print(f"  feedback: {ODOM_TOPIC}, exact {ODOM_FRAME} -> {BASE_FRAME}")
    print(
        f"  pulse: one axis, vx=+/-{PULSE_SPEED_MPS:.2f} or "
        f"vy=+/-{MAX_ABS_LATERAL_MPS:.2f} m/s, up to {pulse_seconds:.2f} s; "
        f"at most {max_pulses} pulses"
    )
    print(
        f"  settle: {SETTLE_MIN_SECONDS:.2f}-{SETTLE_MAX_SECONDS:.2f} s of zero "
        f"commands; goal decisions only after endpoint stability"
    )
    print(
        f"  completion: <= {GOAL_TOLERANCE_M:.2f} m at a settled endpoint; "
        f"total deadline {duration:.1f} s"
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

    trace = _new_trace(args, forward, left, duration, pulse_seconds, max_pulses)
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
        continuous._configure_local_ros_environment()
        with continuous.CommandOwnerLock(tool_name="g1_pulsed_relative_goal_probe"):
            source = continuous.RosOdomSource("g1_pulsed_relative_goal_probe")
            sdk = planar.load_sdk(sdk_root)
            print(f"Verified SDK import: {sdk['origin']}")
            sdk["ChannelFactoryInitialize"](0, args.interface)
            client = sdk["LocoClient"]()
            client.SetTimeout(planar.RPC_TIMEOUT_SECONDS)
            client.Init()
            start_state = planar.require_stationary_fsm(client)
            print(f"Verified start state: FSM {start_state[0]}, fsm_mode {start_state[1]}")
            result = execute_pulsed_goal(
                client,
                source,
                forward,
                left,
                duration,
                pulse_seconds,
                max_pulses,
                trace,
            )
            trace["status"] = result["status"]
            trace["reason"] = result["reason"]
            print(
                f"[COMPLETE] {result['reason']}; pulses {result['pulse_count']}; "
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
            continuous._write_trace(trace_path, trace)
            print(f"Trace written: {trace_path}")
        except Exception as error:
            print(f"[TRACE ERROR] {error}")
            if exit_code == 0:
                exit_code = 3
        signal.signal(signal.SIGTERM, previous_sigterm)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
