#!/usr/bin/env python3
"""Live-pose, raw-cloud path follower for a supervised Unitree G1.

Direct mode owns one continuous 20 Hz command stream to an immutable map
``x/y/yaw`` goal.  At 5 Hz it recomputes a current-pose route from fresh
FAST-LIO feedback and exact-time MID-360 plus RGB-D points: ``CLEAR_DIRECT``
uses the direct line and ``DETOUR`` installs a local waypoint path.  When no
complete local path is visible, short sensor-certified recovery primitives
may move forward, laterally, backward, or rotate before stopping to observe
and replan.  No Nav2 planner or costmap participates in that mode.

The program never changes FSM.  Every physical request still requires exact
FSM 501/fsm_mode 0, explicit operator attestations, fresh pose/sensor data, a
cooperative command-owner lock, and a non-overwriting trace.  Immediately
before every velocity RPC, an independent exact-time swept-footprint guard can
force zero regardless of the proposed route.  Link/process loss remains
bounded by the 250 ms firmware watchdog attached to each request.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

import numpy as np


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
    GOAL_YAW_EXIT_TOLERANCE_RAD,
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
from g1_nav_dashboard.frozen_horizon import freeze_horizon
from g1_nav_dashboard.frozen_horizon_motion import CANONICAL_SAFETY_POLICY
from g1_nav_dashboard.frozen_motion_supervision import (
    FrozenMotionRuntimeStatus,
    FrozenMotionSupervision,
)
from g1_nav_dashboard.local_collision_geometry import (
    Footprint,
    G1_GROUND_REJECTION_CLEARANCE_M,
    SelfReturnExclusion,
    StopModel,
    decode_canonical_xyz,
    evaluate_swept_footprint,
    rigid_transform_xyz,
)
from g1_nav_dashboard.raw_cloud_detour import (
    BLOCKED as RAW_PATH_BLOCKED,
    CLEAR_DIRECT as RAW_PATH_CLEAR_DIRECT,
    DETOUR as RAW_PATH_DETOUR,
    RawCloudDetourConfig,
    RawCloudDetourResult,
    RawCloudPathRevalidationResult,
    plan_raw_cloud_detour,
    revalidate_raw_cloud_path,
)
from g1_nav_dashboard.stable_raw_cloud_detour import (
    StableRawCloudDetourConfig,
    StableRawCloudDetourPlanner,
)
from g1_nav_dashboard.raw_prefix_continuation import RawPrefixContinuation
from g1_nav_dashboard.obstacle_track_memory import (
    AlphaBetaObstacleTracker,
    AlphaBetaTrackConfig,
)
from g1_nav_dashboard.active_local_recovery import (
    BLOCKED as ACTIVE_RECOVERY_BLOCKED,
    DIRECT as ACTIVE_RECOVERY_DIRECT,
    ActiveLocalRecoveryConfig,
    ActiveLocalRecoveryPlanner,
    ActiveRecoveryDecision,
    RecoveryPrimitive,
    blend_recovery_command,
    recovery_transition_requires_zero,
)
from g1_nav_dashboard.map_geometry import compose_planar_pose, quaternion_to_yaw
from g1_nav_dashboard.direct_route_v1 import (
    DIRECT_ROUTE_SCHEMA_VERSION,
    LoadedDirectRoute as DirectRoute,
    direct_route_points,
    load_direct_route as _load_direct_route_v1,
)
from g1_nav_dashboard.reviewed_plan_v2 import (
    REVIEWED_PLAN_SCHEMA_VERSION,
    REVIEWED_PLAN_SCOPE as _SHARED_REVIEWED_PLAN_SCOPE,
    LoadedReviewedPlan as ReviewedPlan,
    load_reviewed_plan as _load_reviewed_plan_v2,
    reviewed_points_digest,
)
from g1_nav_dashboard.local_path_preview import (
    LocalPreviewState,
    compute_local_path_preview,
)
from g1_nav_dashboard.rolling_horizon_supervisor import (
    CommandGate,
    EndpointKind,
    MotionPhase,
    PreviewKind,
)


SafetyAbort = base.SafetyAbort


class CollisionGuardRecheck(SafetyAbort):
    """A fail-closed raw-sensor veto that requires stopped recertification."""


class CollisionGuardAvailabilityRecheck(CollisionGuardRecheck):
    """A recoverable raw sample/freshness/TF lapse while commands stay zero."""


class OdomAvailabilityRecheck(SafetyAbort):
    """A transient pose-input lapse that requires a stopped reacquisition."""

    def __init__(self, reason: str, diagnostics: Mapping[str, Any] | None = None):
        super().__init__(reason)
        self.diagnostics = dict(diagnostics or {})


OPERATOR_STOP_REASON = "SIGINT/SIGTERM or keyboard interruption"


class OperatorStopRequested(RuntimeError):
    """A cooperative operator STOP observed at a safe Python checkpoint."""


@dataclass
class OperatorStopRequest:
    """Signal-safe state shared by the process boundary and control loops.

    The POSIX handler performs assignments only.  In particular, it never
    raises asynchronously into a pybind11/Unitree SDK or ROS call.  Control
    loops inspect this state before and after input polling and immediately
    before a nonzero-capable velocity RPC.
    """

    requested: bool = False
    signal_number: int | None = None

    def request(self, signal_number: int | None = None) -> None:
        if not self.requested:
            self.signal_number = signal_number
        self.requested = True

    def raise_if_requested(self) -> None:
        if self.requested:
            raise OperatorStopRequested(OPERATOR_STOP_REASON)

    def as_dict(self) -> dict[str, Any]:
        signal_name = None
        if self.signal_number is not None:
            try:
                signal_name = signal.Signals(self.signal_number).name
            except (TypeError, ValueError):
                signal_name = f"SIGNAL_{self.signal_number}"
        return {
            "requested": self.requested,
            "signal_number": self.signal_number,
            "signal_name": signal_name,
            "cooperative": True,
        }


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
LOCAL_GRID_TOPIC = "/costmap/costmap"
MID360_OBSTACLE_TOPIC = "/g1/navigation/obstacle_cloud"
RGBD_OBSTACLE_TOPIC = "/g1/navigation/rgbd_obstacle_cloud"
COLLISION_CLOUD_TOPIC_TYPE = "sensor_msgs/msg/PointCloud2"
ODOM_TOPIC_TYPE = "nav_msgs/msg/Odometry"
COLLISION_SOURCES = {
    "mid360": {
        "topic": MID360_OBSTACLE_TOPIC,
        "type": COLLISION_CLOUD_TOPIC_TYPE,
        "frame": "fastlio_body",
        "receive_stale_s": 0.30,
        "header_stale_s": 0.50,
    },
    "rgbd": {
        "topic": RGBD_OBSTACLE_TOPIC,
        "type": COLLISION_CLOUD_TOPIC_TYPE,
        "frame": "d435_color_optical_frame",
        "receive_stale_s": 0.60,
        "header_stale_s": 0.80,
    },
}
# The normalized navigation frame deliberately retains FAST-LIO's original
# vertical datum: Z=0 is the stationary MID-360 plane and the qualified floor
# is below it.  The compact supervised-test profile keeps the measured
# 1.32 x 0.45 x 0.20 m physical body unchanged while budgeting exactly 0.10 m
# per physical side for walking/pose allowance plus route residual:
#
#   0.225 physical half-width
# + 0.030 gait + 0.020 balance + 0.040 lateral pose uncertainty
# + 0.010 planned residual = 0.325 m per side
#
# Consequently a route between two obstacle boundaries needs 0.650 m and
# leaves 0.10 m beside each side of the 0.45 m body.  The exact current and
# previous command stopping sweeps remain mandatory at every 20 Hz RPC.
G1_COLLISION_FOOTPRINT = Footprint(
    # The 2026-09-02 chair trace's only geometric command veto was a flat
    # RGB-D point 0.10044 m above the measured floor: 0.44 mm above the old
    # cutoff and disconnected from the chair.  Treat the lowest 0.12 m as the
    # operator-approved mat/tiny-obstacle band.  Chair posts, seats, walls and
    # other vertically supported geometry remain inside the 1.32 m collision
    # interval and both raw sources remain mandatory.
    ground_rejection_clearance_m=0.12,
    # Preserve the ordinary 12 cm mat-noise cutoff, while allowing only
    # current-frame RGB-D low returns with vertical structure and local 3-D
    # relief down to the measured hard floor band. This exposes chair casters
    # to planning and the exact command veto without making display boxes or
    # a costmap authoritative.
    structural_low_min_height_m=G1_GROUND_REJECTION_CLEARANCE_M,
    gait_margin_m=0.03,
    balance_margin_m=0.02,
)
G1_COLLISION_STOP_MODEL = StopModel(
    longitudinal_uncertainty_m=0.05,
    lateral_uncertainty_m=0.04,
)
# Chair trials exposed raw RGB-D returns 9.1--9.7 cm from the measured
# left-leg centre.  The operator explicitly permits ignoring tiny leg-sized
# returns at these two centres; widening by 1 cm removes those measured self
# returns without clearing the surrounding 10 cm route corridor.
G1_SELF_RETURN_EXCLUSION = SelfReturnExclusion(leg_radius_m=0.10)
G1_RAW_CLOUD_DETOUR_CONFIG = RawCloudDetourConfig(
    floor_z_m=G1_COLLISION_FOOTPRINT.floor_z_in_base_m,
    min_height_m=G1_COLLISION_FOOTPRINT.ground_rejection_clearance_m,
    structural_low_min_height_m=(
        G1_COLLISION_FOOTPRINT.structural_low_min_height_m
    ),
    max_height_m=G1_COLLISION_FOOTPRINT.physical_body_height_m,
    required_clearance_m=0.01,
    detour_tracking_reserve_m=0.01,
)
G1_STABLE_RAW_CLOUD_DETOUR_CONFIG = StableRawCloudDetourConfig(
    # Preserve the proven 0.8-second, two-observation spatial consensus used
    # by the successful chair trials.  Removing it made independent 0.3 s
    # scans drive 51 material route updates and 50 recovery handoffs in one
    # failed mission, versus 6/3 in the successful reference.  This bounded
    # vote rejects one-frame speckle; it is not long-term obstacle memory.
    # Alpha-Beta tracks remain shadow-only and cannot authorize a route.
    enable_persistent_points=True,
)
G1_ALPHA_BETA_TRACK_CONFIG = AlphaBetaTrackConfig(alpha=0.30, beta=0.05)
G1_ACTIVE_LOCAL_RECOVERY_CONFIG = ActiveLocalRecoveryConfig(
    required_clearance_m=0.01,
    # Straight and coupled motion retain the requested 0.10 m physical-side
    # contract.  Pure yaw gets a bounded extra reserve because the return trace
    # measured 0.14 m of accumulated centre translation during a nominal
    # in-place turn.  Cap the resulting physical stand-off at the operator's
    # explicit 0.20 m maximum; fresh pose/raw guards still follow any measured
    # drift every 20 Hz cycle instead of assuming an ideal stationary centre.
    rotation_required_clearance_m=0.11,
    prefer_lateral_before_rotation=False,
    enable_coupled_recovery_commands=True,
    translation_yaw_gain=0.60,
    rotate_rate_rad_s=0.18,
    direct_duration_s=1.20,
    detour_duration_s=1.50,
    rotate_duration_s=1.20,
    coupled_advance_duration_s=1.50,
    rotation_first_goal_bearing_rad=math.radians(30.0),
    route_commitment_fraction=0.75,
    # The 0.12 m/s² command blend can need longer than one nominal primitive
    # wall time to realize 75% of its constant-twist displacement. Fresh exact
    # raw sweeps may renew the same map-fixed command, but never beyond twice
    # its original duration and never after a collision/feedback lapse.
    route_commitment_max_lease_scale=2.0,
    route_switch_score_margin=0.20,
    route_switch_min_observations=2,
    # Before accepting even an otherwise-clear long route, deliberately scan
    # the two front-side sectors that the body can occlude at the stationary
    # start.  ActiveLocalRecoveryPlanner owns the exact swept-volume checks
    # for both rotations; this value only enables that bounded policy.
    startup_observation_sweep_rad=math.radians(12.0),
    # User-requested context split: shift to clear a blocked front corridor;
    # once the front sweep is clear, stop accumulating sideways drift and
    # prefer a safe turn that improves goal heading/visibility.
    blocked_front_shift_bonus=0.60,
    clear_front_heading_rotation_bonus=0.60,
    clear_front_lateral_penalty=0.55,
    blocked_direct_release_clearance_m=0.01,
    hold_zero_during_direct_release_qualification=False,
)
# The route planner already reserves 1 cm beyond the gait/balance/pose
# envelope, and both ordinary tracking and recovery require the final 1 cm
# residual that makes the physical obstacle-buffer radius 10 cm.  The live
# 2026-09-03 return run showed that the final command guard was weaker: it
# admitted ordinary tracker rotations with only 3.2 mm residual clearance and
# the physical G1 touched the chair.  Apply the same positive-clearance
# contracts at the final 20 Hz command boundary.  The previous command is part
# of the sweep, so a just-ended turn retains the rotation margin while braking.
G1_COMMAND_REQUIRED_CLEARANCE_M = G1_RAW_CLOUD_DETOUR_CONFIG.required_clearance_m
G1_ROTATION_COMMAND_REQUIRED_CLEARANCE_M = (
    G1_ACTIVE_LOCAL_RECOVERY_CONFIG.rotation_required_clearance_m
)
# The exact raw guard remains binary at the 0.10 m physical boundary.  Inside
# a narrow approach band, reduce translation before that binary stop is
# reached so a route handoff does not arrive beside a chair at the full
# 0.20 m/s command.  This changes speed, not admitted geometry: it neither
# widens the 0.65 m two-obstacle opening nor permits a blocked command.
PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M = 0.05
PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M = (
    G1_COMMAND_REQUIRED_CLEARANCE_M
)
PROXIMITY_TAPER_MINIMUM_TRANSLATION_SCALE = 0.50
G1_EFFECTIVE_HALF_WIDTH_M = (
    G1_COLLISION_FOOTPRINT.static_half_width_m
    + G1_COLLISION_STOP_MODEL.pose_lateral_margin_m
)
G1_EFFECTIVE_HALF_LENGTH_M = (
    G1_COLLISION_FOOTPRINT.static_half_length_m
    + G1_COLLISION_STOP_MODEL.pose_longitudinal_margin_m
)
G1_PLANNED_PHYSICAL_SIDE_CLEARANCE_M = (
    G1_EFFECTIVE_HALF_WIDTH_M
    - G1_COLLISION_FOOTPRINT.physical_half_width_m
    + G1_RAW_CLOUD_DETOUR_CONFIG.required_clearance_m
)
G1_MINIMUM_TWO_OBSTACLE_GAP_M = 2.0 * (
    G1_EFFECTIVE_HALF_WIDTH_M
    + G1_RAW_CLOUD_DETOUR_CONFIG.required_clearance_m
)
G1_OUTSIDE_TURN_PHYSICAL_CLEARANCE_M = (
    min(
        G1_EFFECTIVE_HALF_LENGTH_M
        - G1_COLLISION_FOOTPRINT.physical_half_length_m,
        G1_EFFECTIVE_HALF_WIDTH_M
        - G1_COLLISION_FOOTPRINT.physical_half_width_m,
    )
    + G1_ROTATION_COMMAND_REQUIRED_CLEARANCE_M
)
if not math.isclose(G1_PLANNED_PHYSICAL_SIDE_CLEARANCE_M, 0.10, abs_tol=1e-12):
    raise RuntimeError("live G1 route profile must preserve 0.10 m per side")
if not math.isclose(G1_MINIMUM_TWO_OBSTACLE_GAP_M, 0.65, abs_tol=1e-12):
    raise RuntimeError("live G1 middle-gap contract must remain exactly 0.65 m")
if not math.isclose(
    G1_OUTSIDE_TURN_PHYSICAL_CLEARANCE_M, 0.20, abs_tol=1e-12
):
    raise RuntimeError(
        "live G1 pure-turn profile must preserve the 0.20 m maximum stand-off"
    )
if not (
    PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M
    > PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M
    >= 0.0
):
    raise RuntimeError("live G1 proximity taper clearance band is invalid")
PLANNER_ID = "GridBased"
REPLAN_PERIOD_SECONDS = 0.75
INITIAL_READY_TIMEOUT_SECONDS = 20.0
# The direct raw-guard controller may start while FAST-LIO is completing a
# transient scan/TF refresh.  One live run recovered roughly one second after
# the legacy 20 s wall and then completed normally on an immediate retry.
# Keep zero and continue the same fresh-sample qualification for a bounded
# extra interval; hard endpoint/type/frame failures still raise immediately.
RAW_INITIAL_READY_TIMEOUT_SECONDS = 35.0
# A pose lapse must stop motion well before it becomes a hard source failure.
# These active thresholds are deliberately above the observed healthy maxima
# (0.152 s receive, 0.223 s header) but below the old immediate-abort bounds.
ODOM_RECEIVE_STALE_SECONDS = 0.20
ODOM_HEADER_STALE_SECONDS = 0.30
ODOM_QUALIFY_RECEIVE_SECONDS = 0.15
ODOM_QUALIFY_HEADER_SECONDS = 0.25
# FAST-LIO produced one isolated 0.104 m correction during an otherwise
# healthy chair run.  The legacy relative-goal probe's 0.10 m per-message
# limit was not derived from this 20 Hz controller and aborted four
# millimetres past its boundary.  This still-bounded continuous-motion limit
# accepts ordinary scan-match correction; freshness, map-correction, raw
# swept-volume and recovery-discontinuity checks remain independent.
CONTINUOUS_MAX_ODOM_POSE_JUMP_M = 0.15
ODOM_QUALIFY_SAMPLE_COUNT = 4
ODOM_QUALIFY_SPAN_SECONDS = 0.25
ODOM_NO_ADVANCE_ABORT_SECONDS = 3.0
ODOM_REACQUIRE_ABORT_SECONDS = 10.0
ODOM_FUTURE_TOLERANCE_SECONDS = 0.15
READY_STALE_SECONDS = 0.75
LOCAL_GRID_RECEIVE_STALE_SECONDS = 0.50
LOCAL_GRID_HEADER_STALE_SECONDS = 0.50
TF_FUTURE_TOLERANCE_SECONDS = 0.15
PATH_STALE_SECONDS = 10.0
MAX_PATH_CROSS_TRACK_M = 0.30
DEFAULT_MISSION_SECONDS = 120.0
MAX_PLAN_FAILURES = 4
STALL_WINDOW_SECONDS = 10.0
STALL_IMPROVEMENT_M = 0.025
STALL_MIN_ACTIVE_SPEED_MPS = 0.10
STALL_MAX_SAMPLE_INTERVAL_SECONDS = 0.25
# A final-yaw command that produces no measured rotation must not remain active
# until the 120 s mission timeout.  This watchdog is deliberately fail-closed:
# after the new chair-contact evidence it reports and holds zero rather than
# increasing angular authority near an obstacle.
FINAL_YAW_RESPONSE_WINDOW_SECONDS = 3.0
FINAL_YAW_RESPONSE_MIN_PROGRESS_RAD = math.radians(0.75)
FINAL_YAW_RESPONSE_MAX_SAMPLE_GAP_SECONDS = 0.25
ARRIVAL_HOLD_SECONDS = 0.60
POST_STOP_OBSERVE_SECONDS = 3.0
FSM_CHECK_PERIOD_SECONDS = 0.25
CALLBACK_DRAIN_LIMIT = 64
CALLBACK_DRAIN_BUDGET_SECONDS = 0.010
COLLISION_CLOUD_HISTORY_DEPTH = 4
LOCAL_GRID_HISTORY_DEPTH = 4
RAW_CLEAR_RESUME_SECONDS = 0.30
# Route selection is deliberately slower than the 20 Hz command-boundary raw
# guard.  The 2026-09-01 chair trace showed synchronous route planning taking
# 87 ms median / 112 ms p95; running it at 5 Hz fragmented the command loop.
# The raw swept-volume veto still runs before every command, while the route
# arbiter refreshes at a bounded ~3.3 Hz.
RAW_PATH_REPLAN_PERIOD_SECONDS = 0.30
# Initial motion still needs two independent raw observations.  Once a route
# is active, however, a competing non-blocked class is only an *alternative*:
# the incumbent remains command-authority under the exact 20 Hz stopping-sweep
# veto while the alternative proves persistent.  A one-frame DIRECT/DETOUR
# fluctuation must never restart the gait.
RAW_PATH_INITIAL_CONFIRM_SECONDS = 0.20
RAW_PATH_INITIAL_CONFIRM_SAMPLES = 2
RAW_PATH_SWITCH_CONFIRM_SECONDS = 1.00
RAW_PATH_SWITCH_CONFIRM_SAMPLES = 4
COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS = 0.20
# Keep half of the exact-time command-authority window in reserve before the
# final swept-volume evaluation.  The loop normally acquires a snapshot only
# a few lines before planning/command selection, so this causes no extra work
# on ordinary 20 Hz cycles.  It matters when an asynchronous advisory finishes
# and its one-candidate current-geometry revalidation consumes much of that
# snapshot's 0.20 s authority: refresh once at the command boundary instead of
# inserting an avoidable zero merely because advisory work used the clock.
COLLISION_SNAPSHOT_COMMAND_REFRESH_AGE_SECONDS = (
    COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS * 0.50
)
# Route generation is advisory and never authorizes a velocity RPC.  Allow a
# bounded extra 0.10 s for dense-cloud scoring, then require the normal fresh
# <=0.20 s exact-time snapshot again before the first nonzero command.  The
# former shared 0.20 s limit repeatedly discarded a valid route at 0.203 s and
# restarted the expensive computation while the robot remained stopped.
RAW_ROUTE_PLAN_MAX_SNAPSHOT_AGE_SECONDS = 0.30
# An advisory may outlive the 0.30 s geometry window only long enough to be
# checked against a newer exact two-source snapshot.  This cap matches the
# stable planner's bounded evidence horizon; it is planner-state lifetime,
# never command authority.  Every RPC keeps the separate 0.20 s limit above.
RAW_ROUTE_PLAN_STATE_MAX_AGE_SECONDS = (
    G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.evidence_horizon_s
)
# The asynchronous planner may finish against a slightly earlier robot pose
# while the already-installed route continues under the exact 20 Hz command
# guard.  Results outside one bounded control-horizon displacement are stale
# advisory geometry and are discarded; they never stop or authorize motion.
ASYNC_RAW_PLAN_MAX_POSE_DRIFT_M = 0.08
ASYNC_RAW_PLAN_MAX_YAW_DRIFT_RAD = math.radians(8.0)
ASYNC_RAW_PLAN_SHUTDOWN_WAIT_SECONDS = 0.05
RAW_PATH_TOPIC = "/g1/navigation/direct_live_path"
CONFIRMATION = "G1 CONTINUOUS NAV2 PATH"
DIRECT_CONFIRMATION = "G1 DIRECT SENSOR GUARDED ROUTE"
DEFAULT_TRACE_DIR = (
    Path.home() / "unitree_g1_vibes" / "telemetry" / "navigation" / "continuous_path"
)


def _is_pure_rotation_command(
    vx_mps: float, vy_mps: float, omega_rad_s: float
) -> bool:
    """Return true only for a commanded yaw with no planar translation."""

    return bool(
        math.hypot(float(vx_mps), float(vy_mps)) <= 1.0e-9
        and abs(float(omega_rad_s)) > 1.0e-9
    )


def _startup_sweep_rpc_matches_selected_primitive(
    primitive_name: str,
    velocity: tuple[float, float, float],
) -> bool:
    """Whether the sent RPC can acknowledge the selected look-sweep turn.

    A transition blend may still be sending the preceding translational
    command while the planner has already selected ``ROTATE_LEFT`` or
    ``ROTATE_RIGHT``.  That successful but different RPC is not execution
    evidence for the observation sweep.  Only an actually sent pure-yaw
    command with the selected sign can start or acknowledge that phase.
    """

    try:
        vx_mps, vy_mps, omega_rad_s = (
            float(value) for value in velocity
        )
    except (TypeError, ValueError):
        return False
    if not all(
        math.isfinite(value) for value in (vx_mps, vy_mps, omega_rad_s)
    ):
        return False
    if not _is_pure_rotation_command(vx_mps, vy_mps, omega_rad_s):
        return False
    return bool(
        (primitive_name == "ROTATE_LEFT" and omega_rad_s > 0.0)
        or (primitive_name == "ROTATE_RIGHT" and omega_rad_s < 0.0)
    )


def _endpoint_gid_hex(endpoint: Any) -> str:
    """Return one non-zero DDS endpoint GID as stable hex, or ``""``."""

    value = getattr(endpoint, "endpoint_gid", None)
    if value is None:
        return ""
    try:
        octets = bytes(int(item) & 0xFF for item in value)
    except (TypeError, ValueError, OverflowError):
        return ""
    if not octets or not any(octets):
        return ""
    return octets.hex()


TRANSLATION_MODES = frozenset(("track", "reverse", "active_direct"))
# Physical commands follow only the immutable reviewed route and cross the RPC
# boundary only after both exact-time raw stopping sweeps are CLEAR.
RAW_GUARDED_EXECUTION_RELEASED = True
REVIEWED_PLAN_SCOPE = _SHARED_REVIEWED_PLAN_SCOPE
REVIEWED_PLAN_MAX_AGE_SECONDS = 15.0
REVIEWED_PLAN_FUTURE_TOLERANCE_SECONDS = 1.0
DIRECT_ROUTE_MAX_AGE_SECONDS = 15.0
DIRECT_ROUTE_FUTURE_TOLERANCE_SECONDS = 1.0


@dataclass
class OdomQualificationWindow:
    """Require a short run of distinct, fresh, advancing odometry samples."""

    sample_count: int = 0
    first_stamp_ns: int | None = None
    last_stamp_ns: int | None = None
    last_sequence: int | None = None
    compatibility_bypass: bool = False

    def reset(self) -> None:
        self.sample_count = 0
        self.first_stamp_ns = None
        self.last_stamp_ns = None
        self.last_sequence = None
        self.compatibility_bypass = False

    def observe(
        self,
        observation: Mapping[str, Any],
        *,
        allow_compatibility_bypass: bool = False,
    ) -> bool:
        """Return true only after the complete fresh advancing window.

        Missing evidence fails closed.  The explicit compatibility option is
        used only by offline controller fakes; the real NavigationSource
        always supplies every field below.
        """

        required = (
            "odom_sequence",
            "odom_stamp_ns",
            "odom_age_s",
            "odom_header_age_s",
        )
        if not all(name in observation for name in required):
            self.reset()
            if allow_compatibility_bypass:
                self.compatibility_bypass = True
                return True
            return False
        try:
            sequence = int(observation["odom_sequence"])
            stamp_ns = int(observation["odom_stamp_ns"])
            receive_age = float(observation["odom_age_s"])
            header_age = float(observation["odom_header_age_s"])
        except (TypeError, ValueError, OverflowError):
            self.reset()
            return False
        if (
            sequence <= 0
            or stamp_ns <= 0
            or not all(math.isfinite(value) for value in (receive_age, header_age))
            or receive_age < 0.0
            or header_age < 0.0
            or receive_age > ODOM_QUALIFY_RECEIVE_SECONDS
            or header_age > ODOM_QUALIFY_HEADER_SECONDS
        ):
            self.reset()
            return False
        if self.last_sequence is not None:
            if sequence == self.last_sequence and stamp_ns == self.last_stamp_ns:
                return self.qualified
            if sequence <= self.last_sequence or stamp_ns <= int(self.last_stamp_ns):
                self.reset()
                return False
        if self.first_stamp_ns is None:
            self.first_stamp_ns = stamp_ns
        self.last_sequence = sequence
        self.last_stamp_ns = stamp_ns
        self.sample_count += 1
        return self.qualified

    @property
    def span_s(self) -> float:
        if self.first_stamp_ns is None or self.last_stamp_ns is None:
            return 0.0
        return max(0.0, (self.last_stamp_ns - self.first_stamp_ns) / 1.0e9)

    @property
    def qualified(self) -> bool:
        return self.compatibility_bypass or (
            self.sample_count >= ODOM_QUALIFY_SAMPLE_COUNT
            and self.span_s >= ODOM_QUALIFY_SPAN_SECONDS
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "required_sample_count": ODOM_QUALIFY_SAMPLE_COUNT,
            "span_s": self.span_s,
            "required_span_s": ODOM_QUALIFY_SPAN_SECONDS,
            "latest_sequence": self.last_sequence,
            "latest_stamp_ns": self.last_stamp_ns,
            "qualified": self.qualified,
            "compatibility_bypass": self.compatibility_bypass,
        }


@dataclass
class OdomReacquireState:
    """Fail-closed runtime odometry hold with bounded recovery hysteresis."""

    active: bool = False
    hold_started_at_s: float | None = None
    last_sequence: int | None = None
    last_advance_at_s: float | None = None
    qualification: OdomQualificationWindow = field(
        default_factory=OdomQualificationWindow
    )

    def _note_advancement(self, now: float, observation: Mapping[str, Any]) -> None:
        try:
            sequence = int(observation.get("odom_sequence", 0))
        except (TypeError, ValueError, OverflowError):
            return
        if sequence <= 0 or (
            self.last_sequence is not None and sequence <= self.last_sequence
        ):
            return
        try:
            received_at = float(observation.get("odom_received_at_s", math.nan))
        except (TypeError, ValueError, OverflowError):
            received_at = math.nan
        if not math.isfinite(received_at):
            try:
                received_at = float(now) - max(
                    0.0, float(observation.get("odom_age_s", 0.0))
                )
            except (TypeError, ValueError, OverflowError):
                received_at = float(now)
        self.last_sequence = sequence
        self.last_advance_at_s = min(float(now), received_at)

    def enter(
        self, now: float, observation: Mapping[str, Any], *, reset_window: bool = True
    ) -> None:
        now = float(now)
        if not self.active:
            self.active = True
            self.hold_started_at_s = now
            self.last_sequence = None
            self.last_advance_at_s = None
        self._note_advancement(now, observation)
        if reset_window:
            self.qualification.reset()

    def observe_fresh(self, now: float, observation: Mapping[str, Any]) -> bool:
        if not self.active:
            raise ValueError("odometry reacquisition is not active")
        self._note_advancement(float(now), observation)
        return self.qualification.observe(observation)

    def _no_advance_reference_s(self) -> float | None:
        if self.hold_started_at_s is None:
            return self.last_advance_at_s
        if self.last_advance_at_s is None:
            return self.hold_started_at_s
        # The observation which triggered the hold can carry a receive time
        # from before the hold began.  Recovery grace starts when zero is
        # commanded, never retroactively from that already-stale callback.
        return max(self.hold_started_at_s, self.last_advance_at_s)

    def abort_reason(self, now: float) -> str | None:
        if not self.active or self.hold_started_at_s is None:
            return None
        now = float(now)
        hold_age = max(0.0, now - self.hold_started_at_s)
        advance_reference = self._no_advance_reference_s()
        assert advance_reference is not None
        no_advance_age = max(0.0, now - advance_reference)
        if no_advance_age > ODOM_NO_ADVANCE_ABORT_SECONDS:
            return (
                "odometry did not advance for "
                f"{no_advance_age:.3f} s during stopped reacquisition "
                f"(limit {ODOM_NO_ADVANCE_ABORT_SECONDS:.2f} s)"
            )
        if hold_age > ODOM_REACQUIRE_ABORT_SECONDS:
            return (
                "odometry did not regain a stable fresh sample window within "
                f"{hold_age:.3f} s (limit {ODOM_REACQUIRE_ABORT_SECONDS:.1f} s)"
            )
        return None

    def as_dict(self, now: float) -> dict[str, Any]:
        hold_age = (
            0.0
            if self.hold_started_at_s is None
            else max(0.0, float(now) - self.hold_started_at_s)
        )
        advance_reference = self._no_advance_reference_s()
        no_advance_age = (
            0.0
            if advance_reference is None
            else max(0.0, float(now) - advance_reference)
        )
        return {
            "active": self.active,
            "hold_elapsed_s": hold_age,
            "no_advance_elapsed_s": no_advance_age,
            "latest_sequence": self.last_sequence,
            "qualification": self.qualification.as_dict(),
        }

    def clear(self) -> None:
        self.active = False
        self.hold_started_at_s = None
        self.last_sequence = None
        self.last_advance_at_s = None
        self.qualification.reset()


@dataclass(frozen=True)
class RollingGridEvidence:
    """One exact-time local-grid/TF/odometry join for motion supervision."""

    snapshot: Any
    map_from_odom: tuple[float, float, float]
    robot_pose_odom: tuple[float, float, float]
    measured_speed_mps: float
    longitudinal_uncertainty_m: float


@dataclass(frozen=True)
class QualifiedCollisionSnapshot:
    """One immutable, exact-time raw-cloud join shared by plan and guard."""

    acquired_at_s: float
    odom_stamp_ns: int
    points_by_source: Mapping[str, np.ndarray]
    source_metadata: Mapping[str, Mapping[str, Any]]
    identity: str

    @property
    def local_grid(self):
        return self.snapshot.as_local_grid(fresh=True)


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


class FinalYawResponseWatchdog:
    """Fail closed when sent final-yaw commands do not rotate the robot."""

    def __init__(
        self,
        *,
        window_s: float = FINAL_YAW_RESPONSE_WINDOW_SECONDS,
        minimum_progress_rad: float = FINAL_YAW_RESPONSE_MIN_PROGRESS_RAD,
        maximum_sample_gap_s: float = FINAL_YAW_RESPONSE_MAX_SAMPLE_GAP_SECONDS,
    ) -> None:
        self.window_s = float(window_s)
        self.minimum_progress_rad = float(minimum_progress_rad)
        self.maximum_sample_gap_s = float(maximum_sample_gap_s)
        self.anchor_at_s: float | None = None
        self.anchor_yaw_rad: float | None = None
        self.direction = 0
        self.last_sent_at_s: float | None = None
        self.last_sent_mode: str | None = None
        self.last_sent_omega_rad_s = 0.0

    def reset(self) -> None:
        self.anchor_at_s = None
        self.anchor_yaw_rad = None
        self.direction = 0

    def evaluate(self, now: float, mode: str, yaw_rad: float) -> bool:
        """Assess only a continuous stream of successfully sent yaw commands."""

        now = float(now)
        yaw = float(yaw_rad)
        if (
            mode != "final_yaw"
            or self.last_sent_mode != "final_yaw"
            or self.last_sent_at_s is None
            or now - self.last_sent_at_s > self.maximum_sample_gap_s
            or abs(self.last_sent_omega_rad_s) <= 1.0e-9
        ):
            self.reset()
            return False
        direction = 1 if self.last_sent_omega_rad_s > 0.0 else -1
        if self.anchor_at_s is None or self.direction != direction:
            self.anchor_at_s = now
            self.anchor_yaw_rad = yaw
            self.direction = direction
            return False
        assert self.anchor_yaw_rad is not None
        directed_progress = direction * wrap_angle(yaw - self.anchor_yaw_rad)
        if directed_progress >= self.minimum_progress_rad:
            self.anchor_at_s = now
            self.anchor_yaw_rad = yaw
            return False
        return now - self.anchor_at_s >= self.window_s

    def mark_sent(
        self, now: float, mode: str, yaw_rad: float, omega_rad_s: float
    ) -> None:
        del yaw_rad
        self.last_sent_at_s = float(now)
        self.last_sent_mode = str(mode)
        self.last_sent_omega_rad_s = float(omega_rad_s)

    def age_s(self, now: float) -> float:
        if self.anchor_at_s is None:
            return 0.0
        return max(0.0, float(now) - self.anchor_at_s)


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


def load_direct_plan(
    value: str,
    mission_start: tuple[float, float, float],
    goal: tuple[float, float, float],
) -> DirectRoute:
    """Load one strict direct leg without planner or costmap evidence."""

    return _load_direct_route_v1(
        value,
        expected_mission_start=mission_start,
        expected_final_target=goal,
        max_age_seconds=DIRECT_ROUTE_MAX_AGE_SECONDS,
        future_tolerance_seconds=DIRECT_ROUTE_FUTURE_TOLERANCE_SECONDS,
    )


def _normalize_mission_request(
    mission_start: tuple[float, float, float],
    goal: tuple[float, float, float],
    max_duration_s: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    values = (*mission_start, *goal, float(max_duration_s))
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("mission start, goal, and duration must be finite")
    duration = float(max_duration_s)
    if duration <= 0.0:
        raise ValueError("--max-duration must be positive")
    return (
        tuple(float(value) for value in mission_start),
        tuple(float(value) for value in goal),
        duration,
    )


def validate_mission_request(
    mission_start: tuple[float, float, float],
    goal: tuple[float, float, float],
    max_duration_s: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Validate the physical endpoint of one reviewed execution leg."""

    start, endpoint, duration = _normalize_mission_request(
        mission_start, goal, max_duration_s
    )
    dx = endpoint[0] - start[0]
    dy = endpoint[1] - start[1]
    if math.hypot(dx, dy) <= GOAL_POSITION_TOLERANCE_M:
        raise ValueError("goal is already inside the position tolerance")
    return start, endpoint, duration


def validate_direct_mission_request(
    mission_start: tuple[float, float, float],
    planned_from: tuple[float, float, float],
    goal: tuple[float, float, float],
    max_duration_s: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Validate a direct leg relative to its fresh request-time start pose."""

    start, endpoint, duration = _normalize_mission_request(
        mission_start, goal, max_duration_s
    )
    planned = tuple(float(value) for value in planned_from)
    if len(planned) != 3 or not all(math.isfinite(value) for value in planned):
        raise ValueError("direct route planned-from pose must be finite")
    distance = math.hypot(endpoint[0] - planned[0], endpoint[1] - planned[1])
    if distance <= GOAL_POSITION_TOLERANCE_M:
        raise ValueError("direct route goal is already inside the position tolerance")
    return start, endpoint, duration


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
        enable_nav2_features: bool = True,
    ) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry, Path as NavPath
        from rclpy.duration import Duration
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import PointCloud2
        from tf2_ros import Buffer, TransformListener
        from g1_nav_dashboard.passive_motion_qualifier import (
            StationaryWindow,
            odometry_snapshot_from_message,
            transform_snapshot_from_message,
        )

        if not isinstance(enable_nav2_features, bool):
            raise ValueError("enable_nav2_features must be boolean")
        self.enable_nav2_features = enable_nav2_features
        if enable_nav2_features:
            from nav2_msgs.action import ComputePathToPose
            from nav_msgs.msg import OccupancyGrid
            from rclpy.action import ActionClient
            from std_msgs.msg import Bool
            from g1_nav_dashboard.passive_motion_qualifier import (
                grid_snapshot_from_message,
            )

        self.rclpy = rclpy
        self.PoseStamped = PoseStamped
        self.NavPath = NavPath
        self.ComputePathToPose = ComputePathToPose if enable_nav2_features else None
        # The dashboard owns SIGINT/SIGTERM and expects them to unwind through
        # the controller's final-zero path.  Letting rclpy install its own
        # handlers can shut the context down underneath spin_once(), producing
        # a misleading "failed to create timer" abort after an operator STOP.
        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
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
        self.runtime_path_publisher = (
            None
            if enable_nav2_features
            else self.node.create_publisher(NavPath, RAW_PATH_TOPIC, qos)
        )
        local_grid_qos = (
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            if enable_nav2_features
            else None
        )
        self._grid_snapshot_from_message = (
            grid_snapshot_from_message if enable_nav2_features else None
        )
        self._odometry_snapshot_from_message = odometry_snapshot_from_message
        self._transform_snapshot_from_message = transform_snapshot_from_message
        # Direct-route ROS callbacks run on their own executor thread while
        # the command thread consumes odometry and collision-cloud history.
        # Keep callback commits short and take immutable snapshots under one
        # lock; decoding, TF and collision geometry remain outside the lock.
        self._sensor_state_lock = threading.RLock()
        self.odom_tracker = base.OdomTracker(
            max_pose_jump_m=CONTINUOUS_MAX_ODOM_POSE_JUMP_M
        )
        self.odom_publisher_identity: str | None = None
        self.latest_odom_snapshot = None
        self.stationary_window = StationaryWindow()
        # The costmap-free controller performs non-trivial raw-cloud route
        # scoring.  Its odometry subscription is therefore latest-state
        # sensor data: BEST_EFFORT + KEEP_LAST(1) prevents an old RELIABLE
        # queue from being replayed after a planning cycle.  Nav2 review mode
        # retains its existing reliable state contract.
        odom_qos = qos if enable_nav2_features else sensor_qos
        self.node.create_subscription(
            Odometry,
            ODOM_TOPIC,
            self._odom_callback,
            odom_qos,
        )
        self.ready_value = False
        self.ready_received_at = 0.0
        self.local_grid_snapshot = None
        self.local_grid_history = deque(maxlen=LOCAL_GRID_HISTORY_DEPTH)
        self.local_grid_error = "waiting for rolling local grid"
        self.action_client = None
        if enable_nav2_features:
            self.node.create_subscription(Bool, READY_TOPIC, self._ready_callback, qos)
            self.node.create_subscription(
                OccupancyGrid,
                LOCAL_GRID_TOPIC,
                self._local_grid_callback,
                local_grid_qos,
            )
        self.tf_buffer = Buffer(cache_time=Duration(seconds=15.0))
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        if enable_nav2_features:
            self.action_client = ActionClient(
                self.node, ComputePathToPose, ACTION_NAME
            )
        self.collision_clouds: dict[str, deque[tuple[Any, float]]] = {
            source_name: deque(maxlen=COLLISION_CLOUD_HISTORY_DEPTH)
            for source_name in COLLISION_SOURCES
        }
        self.collision_decoded: dict[str, tuple[int, Any]] = {}
        self.collision_last_stamp: dict[str, int] = {}
        self.collision_errors: dict[str, str] = {}
        self.collision_publisher_identities: dict[str, str] = {}
        self.last_collision_guard: dict[str, Any] = {
            "state": "UNKNOWN",
            "reason": "collision guard has not run",
        }
        # Exact-time, base-frame points retained from the most recent guard
        # evaluation.  Runtime detour selection may inspect this same snapshot
        # only after the guard has validated publisher ownership, freshness,
        # message layout, and TF.  These points never bypass the per-command
        # swept-footprint veto below.
        self.last_collision_points_base: dict[str, Any] = {}
        self.last_collision_snapshot_metadata: dict[str, Any] = {}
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
        self._callback_executor = None
        self._callback_executor_stop = None
        self._callback_executor_thread = None
        self._callback_executor_error: Exception | None = None
        if not enable_nav2_features:
            # Route scoring used to run in the same thread as ROS callback
            # service.  In a dense scene it takes about 0.19--0.20 s, which
            # starved 10 Hz odometry/MID-360 reception long enough to trip the
            # controller's 0.20 s freshness hold.  Keep callbacks alive while
            # the command thread scores a route; command authority and every
            # exact-time swept-footprint veto remain on the command thread.
            self._callback_executor_stop = threading.Event()
            self._callback_executor = SingleThreadedExecutor(
                context=self.node.context
            )
            self._callback_executor.add_node(self.node)
            self._callback_executor_thread = threading.Thread(
                target=self._callback_executor_main,
                name="g1-direct-ros-callbacks",
                daemon=True,
            )
            self._callback_executor_thread.start()

    def _callback_executor_main(self) -> None:
        try:
            while not self._callback_executor_stop.is_set():
                self._callback_executor.spin_once(timeout_sec=0.02)
        except Exception as error:
            if not self._callback_executor_stop.is_set():
                self._callback_executor_error = error

    def publish_runtime_path(
        self, path_points: tuple[tuple[float, float], ...]
    ) -> None:
        """Publish the current raw-cloud route for supervised display only."""

        if self.runtime_path_publisher is None:
            return
        if len(path_points) < 2 or not all(
            math.isfinite(value) for point in path_points for value in point
        ):
            raise SafetyAbort("runtime raw-cloud path is empty or malformed")
        message = self.NavPath()
        message.header.frame_id = MAP_FRAME
        message.header.stamp = self.node.get_clock().now().to_msg()
        for x, y in path_points:
            pose = self.PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            message.poses.append(pose)
        self.runtime_path_publisher.publish(message)

    def _odom_callback(self, message: Any) -> None:
        observed_at = time.monotonic()
        with self._sensor_state_lock:
            self.odom_tracker.accept(message, observed_at)
            try:
                snapshot = self._odometry_snapshot_from_message(
                    message, observed_at_s=observed_at
                )
            except ValueError as error:
                self.odom_tracker.fatal_error = str(error)
                return
            self.latest_odom_snapshot = snapshot
            self.stationary_window.record(snapshot)

    def _local_grid_callback(self, message: Any) -> None:
        try:
            snapshot = self._grid_snapshot_from_message(
                message, observed_at_s=time.monotonic()
            )
            if snapshot.frame_id != ODOM_FRAME:
                raise ValueError(
                    f"local grid frame is {snapshot.frame_id!r}; expected {ODOM_FRAME!r}"
                )
            if (
                snapshot.width != 160
                or snapshot.height != 120
                or abs(snapshot.resolution_m - 0.05) > 1.0e-9
            ):
                raise ValueError(
                    "local grid geometry must be exactly 160x120 at 0.05 m/cell"
                )
            if abs(snapshot.origin_yaw) > 1.0e-6:
                raise ValueError("local grid origin yaw must be zero")
        except ValueError as error:
            self.local_grid_error = str(error)
            return
        with self._sensor_state_lock:
            previous = self.local_grid_snapshot
            if previous is not None and snapshot.stamp_ns <= previous.stamp_ns:
                self.local_grid_error = "local grid timestamp did not increase"
                return
            self.local_grid_snapshot = snapshot
            self.local_grid_history.append(snapshot)
            self.local_grid_error = ""

    def reset_stationary_window(self) -> None:
        with self._sensor_state_lock:
            self.stationary_window.reset()

    def stopped_status(self, now: float) -> tuple[bool, float, str]:
        with self._sensor_state_lock:
            return self.stationary_window.status(now)

    def _snapshot_odom_state(self) -> tuple[Optional[str], Any, Any]:
        """Return one coherent callback generation of odometry state."""

        with self._sensor_state_lock:
            tracker = getattr(self, "odom_tracker", None)
            return (
                getattr(tracker, "fatal_error", None),
                getattr(tracker, "latest", None),
                getattr(self, "latest_odom_snapshot", None),
            )

    def local_motion_evidence(self, now: float) -> RollingGridEvidence:
        """Join a fresh grid to map<-odom and odom<-base at its exact stamp."""

        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        with self._sensor_state_lock:
            latest_snapshot = self.local_grid_snapshot
            local_grid_error = self.local_grid_error
            local_grid_history = tuple(self.local_grid_history)
            odometry = self.latest_odom_snapshot
        if latest_snapshot is None:
            raise SafetyAbort(local_grid_error or "rolling local grid unavailable")
        if local_grid_error:
            raise SafetyAbort(local_grid_error)
        publisher_count = len(
            self.node.get_publishers_info_by_topic(LOCAL_GRID_TOPIC)
        )
        if publisher_count != 1:
            raise SafetyAbort(
                f"{LOCAL_GRID_TOPIC} must have exactly one publisher; found {publisher_count}"
            )
        receive_age = now - latest_snapshot.observed_at_s
        if receive_age < 0.0 or receive_age > LOCAL_GRID_RECEIVE_STALE_SECONDS:
            raise SafetyAbort(
                f"rolling local grid reception stale for {max(0.0, receive_age):.3f} s"
            )
        now_ns = self.node.get_clock().now().nanoseconds
        header_age = (now_ns - latest_snapshot.stamp_ns) / 1.0e9
        if header_age > LOCAL_GRID_HEADER_STALE_SECONDS:
            raise SafetyAbort(
                f"rolling local grid header stale for {header_age:.3f} s"
            )
        if header_age < -TF_FUTURE_TOLERANCE_SECONDS:
            raise SafetyAbort("rolling local grid timestamp is in the future")
        selected_snapshot = None
        map_from_odom = None
        odom_from_base = None
        last_transform_error: Exception | None = None
        for candidate in reversed(local_grid_history):
            candidate_receive_age = now - candidate.observed_at_s
            candidate_header_age = (now_ns - candidate.stamp_ns) / 1.0e9
            if (
                candidate_receive_age < 0.0
                or candidate_receive_age > LOCAL_GRID_RECEIVE_STALE_SECONDS
                or candidate_header_age > LOCAL_GRID_HEADER_STALE_SECONDS
                or candidate_header_age < -TF_FUTURE_TOLERANCE_SECONDS
            ):
                continue
            requested = Time(nanoseconds=candidate.stamp_ns)
            try:
                map_tf = self.tf_buffer.lookup_transform(
                    MAP_FRAME,
                    ODOM_FRAME,
                    requested,
                    timeout=Duration(seconds=0.0),
                )
                robot_tf = self.tf_buffer.lookup_transform(
                    ODOM_FRAME,
                    BASE_FRAME,
                    requested,
                    timeout=Duration(seconds=0.0),
                )
                map_from_odom = self._transform_snapshot_from_message(
                    map_tf,
                    observed_at_s=now,
                    expected_stamp_ns=candidate.stamp_ns,
                    target_frame=MAP_FRAME,
                    source_frame=ODOM_FRAME,
                )
                odom_from_base = self._transform_snapshot_from_message(
                    robot_tf,
                    observed_at_s=now,
                    expected_stamp_ns=candidate.stamp_ns,
                    target_frame=ODOM_FRAME,
                    source_frame=BASE_FRAME,
                )
            except TransformException as error:
                last_transform_error = error
                continue
            except ValueError as error:
                raise SafetyAbort(
                    f"exact local-grid TF join malformed: {error}"
                ) from error
            selected_snapshot = candidate
            break
        if (
            selected_snapshot is None
            or map_from_odom is None
            or odom_from_base is None
        ):
            raise SafetyAbort(
                "exact local-grid TF join unavailable: "
                + str(last_transform_error or "no fresh transformable grid")
            ) from last_transform_error
        if odometry is None or now - odometry.observed_at_s > ODOM_RECEIVE_STALE_SECONDS:
            raise SafetyAbort("normalized odometry unavailable for local supervision")
        return RollingGridEvidence(
            snapshot=selected_snapshot,
            map_from_odom=map_from_odom.pose,
            robot_pose_odom=odom_from_base.pose,
            measured_speed_mps=odometry.measured_motion_speed_mps,
            longitudinal_uncertainty_m=odometry.longitudinal_uncertainty_m,
        )

    def _collision_cloud_callback(self, source_name: str, message: Any) -> None:
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
            message.header.stamp.nanosec
        )
        received_at = time.monotonic()
        with self._sensor_state_lock:
            previous = self.collision_last_stamp.get(source_name)
            if stamp_ns <= 0:
                self.collision_errors[source_name] = (
                    "zero collision-cloud timestamp"
                )
                return
            if previous is not None and stamp_ns <= previous:
                self.collision_errors[source_name] = (
                    f"non-monotonic collision-cloud timestamp {stamp_ns} "
                    f"<= {previous}"
                )
                return
            self.collision_last_stamp[source_name] = stamp_ns
            self.collision_errors.pop(source_name, None)
            self.collision_clouds[source_name].append((message, received_at))

    def _collision_abort(self, reason: str, **metadata: Any) -> None:
        self.last_collision_guard = {
            "state": "ERROR",
            "reason": str(reason),
            "condition_kind": "HARD_CONTRACT",
            "recoverable": False,
            **metadata,
        }
        raise SafetyAbort("local collision guard unavailable: " + str(reason))

    def _collision_availability_recheck(
        self, reason: str, **metadata: Any
    ) -> None:
        self.last_collision_guard = {
            "state": "UNKNOWN",
            "reason": str(reason),
            "condition_kind": "TRANSIENT_AVAILABILITY",
            "recoverable": True,
            **metadata,
        }
        raise CollisionGuardAvailabilityRecheck(
            "local collision data requires stopped reacquisition: " + str(reason)
        )

    def acquire_collision_snapshot(
        self, now: float
    ) -> QualifiedCollisionSnapshot:
        """Acquire one immutable exact-time MID-360/RGB-D base-frame join.

        Route generation and the command-boundary swept-footprint guard consume
        the same returned object.  This prevents a 5 Hz route decision from
        silently using the preceding control cycle's point cloud.
        """

        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        # Capture a coherent generation from the callback thread.  Never
        # iterate a live deque: a concurrent append can otherwise raise
        # ``RuntimeError: deque mutated during iteration`` or mix generations.
        with self._sensor_state_lock:
            odom = self.odom_tracker.latest
            collision_errors = dict(self.collision_errors)
            collision_histories = {
                source_name: tuple(history)
                for source_name, history in self.collision_clouds.items()
            }
        if odom is None:
            self._collision_availability_recheck(
                "odometry is unavailable for cross-time TF"
            )
        now_ns = self.node.get_clock().now().nanoseconds
        points_by_source = {}
        source_metadata: dict[str, Any] = {}
        for source_name, config in COLLISION_SOURCES.items():
            error = collision_errors.get(source_name)
            if error:
                self._collision_abort(error, source=source_name)
            topic = str(config["topic"])
            publisher_infos = self.node.get_publishers_info_by_topic(topic)
            publisher_count = len(publisher_infos)
            identities = getattr(self, "collision_publisher_identities", None)
            if identities is None:
                identities = {}
                self.collision_publisher_identities = identities
            accepted_gid = identities.get(source_name)
            if publisher_count == 0 and accepted_gid is None:
                # A newly created controller participant may receive samples
                # before its graph cache discovers the producer.  Stay stopped
                # inside the bounded initial gate instead of aborting this safe
                # discovery race.  Once a writer identity has been latched,
                # disappearance is still a hard runtime contract failure.
                self._collision_availability_recheck(
                    f"waiting to discover the sole {topic} publisher",
                    source=source_name,
                    publisher_count=publisher_count,
                )
            if publisher_count != 1:
                self._collision_abort(
                    f"{topic} must have exactly one publisher; found {publisher_count}",
                    source=source_name,
                )
            publisher = publisher_infos[0]
            publisher_type = str(getattr(publisher, "topic_type", ""))
            expected_type = str(config["type"])
            if publisher_type != expected_type:
                self._collision_abort(
                    f"{topic} publisher type {publisher_type!r}; "
                    f"expected {expected_type!r}",
                    source=source_name,
                )
            publisher_gid = _endpoint_gid_hex(publisher)
            if not publisher_gid:
                self._collision_abort(
                    f"{topic} publisher has no valid endpoint GID",
                    source=source_name,
                )
            if accepted_gid is None:
                identities[source_name] = publisher_gid
            elif accepted_gid != publisher_gid:
                self._collision_abort(
                    f"{topic} publisher identity changed from {accepted_gid} "
                    f"to {publisher_gid}",
                    source=source_name,
                )
            history = collision_histories.get(source_name)
            if not history:
                self._collision_availability_recheck(
                    f"waiting for {topic}", source=source_name
                )
            latest_message, latest_received_at = history[-1]
            try:
                latest_frame = str(latest_message.header.frame_id)
                latest_stamp_ns = (
                    int(latest_message.header.stamp.sec) * 1_000_000_000
                    + int(latest_message.header.stamp.nanosec)
                )
            except (AttributeError, TypeError, ValueError, OverflowError) as error:
                self._collision_abort(
                    f"{source_name} collision-cloud header malformed: {error}",
                    source=source_name,
                )
            if latest_stamp_ns <= 0:
                self._collision_abort(
                    f"{source_name} collision-cloud timestamp is not positive",
                    source=source_name,
                )
            latest_receive_age = max(0.0, now - latest_received_at)
            if latest_receive_age > float(config["receive_stale_s"]):
                self._collision_availability_recheck(
                    f"{topic} reception stale for {latest_receive_age:.3f} s",
                    source=source_name,
                )
            if latest_frame != config["frame"]:
                self._collision_abort(
                    f"{topic} frame {latest_frame!r}; "
                    f"expected {config['frame']!r}",
                    source=source_name,
                )
            latest_signed_header_age = (now_ns - latest_stamp_ns) / 1.0e9
            if latest_signed_header_age > float(config["header_stale_s"]):
                self._collision_availability_recheck(
                    f"{topic} header stale for {latest_signed_header_age:.3f} s",
                    source=source_name,
                )
            if latest_signed_header_age < -TF_FUTURE_TOLERANCE_SECONDS:
                self._collision_availability_recheck(
                    f"{topic} timestamp exceeds future tolerance",
                    source=source_name,
                )
            transformed = None
            selected_stamp_ns = 0
            selected_receive_age = 0.0
            selected_signed_header_age = 0.0
            last_transform_error: Exception | None = None
            for message, received_at in reversed(history):
                try:
                    frame_id = str(message.header.frame_id)
                    stamp_ns = (
                        int(message.header.stamp.sec) * 1_000_000_000
                        + int(message.header.stamp.nanosec)
                    )
                except (AttributeError, TypeError, ValueError, OverflowError) as error:
                    self._collision_abort(
                        f"{source_name} collision-cloud header malformed: {error}",
                        source=source_name,
                    )
                if stamp_ns <= 0:
                    self._collision_abort(
                        f"{source_name} collision-cloud timestamp is not positive",
                        source=source_name,
                    )
                if frame_id != config["frame"]:
                    continue
                receive_age = max(0.0, now - received_at)
                signed_header_age = (now_ns - stamp_ns) / 1.0e9
                if (
                    receive_age > float(config["receive_stale_s"])
                    or signed_header_age > float(config["header_stale_s"])
                    or signed_header_age < -TF_FUTURE_TOLERANCE_SECONDS
                ):
                    continue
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
                        self.collision_decoded[source_name] = (
                            stamp_ns,
                            decoded,
                        )
                    else:
                        decoded = cached[1]
                    transform = self.tf_buffer.lookup_transform_full(
                        BASE_FRAME,
                        Time(nanoseconds=int(odom.stamp_ns)),
                        frame_id,
                        Time.from_msg(message.header.stamp),
                        ODOM_FRAME,
                        timeout=Duration(seconds=0.0),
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
                except TransformException as error:
                    last_transform_error = error
                    continue
                except (ValueError, TypeError, AttributeError) as error:
                    self._collision_abort(
                        f"{source_name} collision-cloud decode failed: {error}",
                        source=source_name,
                    )
                selected_stamp_ns = stamp_ns
                selected_receive_age = receive_age
                selected_signed_header_age = signed_header_age
                break
            if transformed is None:
                self._collision_availability_recheck(
                    f"{source_name} has no fresh exact-time transformable "
                    f"cloud: {last_transform_error or 'TF unavailable'}",
                    source=source_name,
                    latest_stamp_ns=latest_stamp_ns,
                )
            points_by_source[source_name] = transformed
            source_metadata[source_name] = {
                "topic": topic,
                "type": expected_type,
                "publisher_gid": publisher_gid,
                "frame": str(config["frame"]),
                "stamp_ns": selected_stamp_ns,
                "latest_stamp_ns": latest_stamp_ns,
                "exact_join_lag_s": max(
                    0.0, (latest_stamp_ns - selected_stamp_ns) / 1.0e9
                ),
                "receive_age_s": selected_receive_age,
                "header_age_s": max(0.0, selected_signed_header_age),
                "point_count": int(transformed.shape[0]),
                "tf_mode": (
                    "freshest transformable exact cross-time sample through "
                    "odom_lio"
                ),
            }

        frozen_points: dict[str, np.ndarray] = {}
        for source_name, points in points_by_source.items():
            frozen = np.array(points, dtype=np.float64, copy=True)
            frozen.setflags(write=False)
            frozen_points[source_name] = frozen
        identity_payload = {
            "odom_stamp_ns": int(odom.stamp_ns),
            "sources": {
                source_name: {
                    "publisher_gid": str(metadata["publisher_gid"]),
                    "stamp_ns": int(metadata["stamp_ns"]),
                    "frame": str(metadata["frame"]),
                }
                for source_name, metadata in sorted(source_metadata.items())
            },
        }
        identity = hashlib.sha256(
            json.dumps(
                identity_payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        snapshot = QualifiedCollisionSnapshot(
            acquired_at_s=float(now),
            odom_stamp_ns=int(odom.stamp_ns),
            points_by_source=MappingProxyType(frozen_points),
            source_metadata=MappingProxyType(
                {
                    source_name: MappingProxyType(dict(metadata))
                    for source_name, metadata in source_metadata.items()
                }
            ),
            identity=identity,
        )
        # Retained only for diagnostics and compatibility with offline probes.
        # The live direct controller plans from ``snapshot`` itself.
        self.last_collision_points_base = dict(snapshot.points_by_source)
        self.last_collision_snapshot_metadata = {
            source_name: dict(metadata)
            for source_name, metadata in snapshot.source_metadata.items()
        }
        return snapshot

    def evaluate_collision_snapshot(
        self,
        snapshot: QualifiedCollisionSnapshot,
        vx_mps: float,
        omega_rad_s: float,
        previous_vx_mps: float,
        previous_omega_rad_s: float,
        *,
        vy_mps: float = 0.0,
        previous_vy_mps: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate one already-qualified snapshot immediately before an RPC."""

        if not isinstance(snapshot, QualifiedCollisionSnapshot):
            self._collision_abort("collision snapshot has the wrong type")
        rotation_sweep_active = bool(
            _is_pure_rotation_command(vx_mps, vy_mps, omega_rad_s)
            or _is_pure_rotation_command(
                previous_vx_mps,
                previous_vy_mps,
                previous_omega_rad_s,
            )
        )
        required_clearance_m = (
            G1_ROTATION_COMMAND_REQUIRED_CLEARANCE_M
            if rotation_sweep_active
            else G1_COMMAND_REQUIRED_CLEARANCE_M
        )
        decision = evaluate_swept_footprint(
            snapshot.points_by_source,
            vx_mps=vx_mps,
            vy_mps=vy_mps,
            omega_rad_s=omega_rad_s,
            previous_vx_mps=previous_vx_mps,
            previous_vy_mps=previous_vy_mps,
            previous_omega_rad_s=previous_omega_rad_s,
            footprint=G1_COLLISION_FOOTPRINT,
            stop_model=G1_COLLISION_STOP_MODEL,
            self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
            required_clearance_m=required_clearance_m,
        )
        metadata = {
            "state": decision.state,
            "reason": decision.reason,
            "condition_kind": (
                "CLEAR" if decision.state == "CLEAR" else "COLLISION"
            ),
            "recoverable": decision.state != "CLEAR",
            "nearest_clearance_m": (
                decision.nearest_clearance_m
                if math.isfinite(decision.nearest_clearance_m)
                else None
            ),
            "blocking_source": decision.blocking_source,
            "blocking_point_base_xyz": decision.blocking_point_base_xyz,
            "corridor_pose_count": decision.corridor_pose_count,
            "required_residual_clearance_m": required_clearance_m,
            "source_support_qualification": decision.geometry_evidence.get(
                "source_support_qualification", {}
            ),
            "snapshot_identity": snapshot.identity,
            "snapshot_odom_stamp_ns": snapshot.odom_stamp_ns,
            "sources": {
                source_name: dict(source_metadata)
                for source_name, source_metadata in snapshot.source_metadata.items()
            },
        }
        self.last_collision_guard = metadata
        if decision.state != "CLEAR":
            raise CollisionGuardRecheck(
                "local collision guard requires stopped recheck: "
                + decision.reason
            )
        return metadata

    def collision_guard(
        self,
        now: float,
        vx_mps: float,
        omega_rad_s: float,
        previous_vx_mps: float,
        previous_omega_rad_s: float,
        *,
        vy_mps: float = 0.0,
        previous_vy_mps: float = 0.0,
    ) -> dict[str, Any]:
        """Compatibility wrapper that acquires and evaluates one snapshot."""

        snapshot = self.acquire_collision_snapshot(now)
        return self.evaluate_collision_snapshot(
            snapshot,
            vx_mps,
            omega_rad_s,
            previous_vx_mps,
            previous_omega_rad_s,
            vy_mps=vy_mps,
            previous_vy_mps=previous_vy_mps,
        )

    def _ready_callback(self, message: Any) -> None:
        with self._sensor_state_lock:
            self.ready_value = bool(message.data)
            self.ready_received_at = time.monotonic()

    @property
    def fatal_error(self) -> Optional[str]:
        return self._snapshot_odom_state()[0]

    @property
    def latest_odom(self):
        return self._snapshot_odom_state()[1]

    def poll(self, timeout_sec: float = 0.0) -> None:
        callback_thread = getattr(self, "_callback_executor_thread", None)
        if callback_thread is not None:
            error = self._callback_executor_error
            if error is not None:
                raise SafetyAbort(f"ROS callback executor failed: {error}")
            if not callback_thread.is_alive() and not self._callback_executor_stop.is_set():
                raise SafetyAbort("ROS callback executor stopped unexpectedly")
            # Preserve poll(timeout) semantics for startup gates without ever
            # spinning this node from two executors concurrently.
            if timeout_sec > 0.0:
                self._callback_executor_stop.wait(float(timeout_sec))
            error = self._callback_executor_error
            if error is not None:
                raise SafetyAbort(f"ROS callback executor failed: {error}")
            return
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

    def _qualify_odom_publisher(self, now: float | None = None) -> str:
        """Latch the exact normalized-odometry writer or wait/fail closed.

        A freshly created DDS participant can briefly discover the topic data
        after it discovers the rest of the session.  Zero discovered writers
        therefore means stopped availability/reacquisition, never permission
        to move and never an immediate hard contract failure.  Once a writer
        is visible, duplicates, type/GID defects, and identity changes remain
        hard failures.
        """

        publisher_infos = self.node.get_publishers_info_by_topic(ODOM_TOPIC)
        accepted_gid = getattr(self, "odom_publisher_identity", None)
        if not publisher_infos:
            observed_at = time.monotonic() if now is None else float(now)
            _, odom, _ = self._snapshot_odom_state()
            diagnostics = self._odom_diagnostics(
                observed_at,
                odom,
                publisher_gid=accepted_gid,
            )
            diagnostics.update(
                {
                    "odom_publisher_count": 0,
                    "odom_publisher_graph_state": "NO_PUBLISHER_DISCOVERED",
                }
            )
            raise OdomAvailabilityRecheck(
                f"{ODOM_TOPIC} has no discovered publisher; stopped pending "
                "DDS rediscovery",
                diagnostics,
            )
        if len(publisher_infos) > 1:
            raise SafetyAbort(
                f"{ODOM_TOPIC} must have exactly one publisher; "
                f"found {len(publisher_infos)}"
            )
        publisher = publisher_infos[0]
        publisher_type = str(getattr(publisher, "topic_type", ""))
        if publisher_type != ODOM_TOPIC_TYPE:
            raise SafetyAbort(
                f"{ODOM_TOPIC} publisher type {publisher_type!r}; "
                f"expected {ODOM_TOPIC_TYPE!r}"
            )
        publisher_gid = _endpoint_gid_hex(publisher)
        if not publisher_gid:
            raise SafetyAbort(f"{ODOM_TOPIC} publisher has no valid endpoint GID")
        if accepted_gid is None:
            self.odom_publisher_identity = publisher_gid
        elif accepted_gid != publisher_gid:
            raise SafetyAbort(
                f"{ODOM_TOPIC} publisher identity changed from "
                f"{accepted_gid} to {publisher_gid}"
            )
        return publisher_gid

    @staticmethod
    def _odom_diagnostics(
        now: float,
        odom: Any | None,
        *,
        header_age_s: float | None = None,
        publisher_gid: str | None = None,
    ) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {
            "odom_sequence": None,
            "odom_stamp_ns": None,
            "odom_received_at_s": None,
            "odom_age_s": None,
            "odom_header_age_s": header_age_s,
            "odom_publisher_gid": publisher_gid,
        }
        if odom is None:
            return diagnostics
        diagnostics.update(
            {
                "odom_sequence": int(odom.sequence),
                "odom_stamp_ns": int(odom.stamp_ns),
                "odom_received_at_s": float(odom.received_at),
                "odom_age_s": max(0.0, float(now) - float(odom.received_at)),
            }
        )
        return diagnostics

    def planner_available(self) -> bool:
        return self.action_client is not None and self.action_client.server_is_ready()

    def planning_ready(self, now: float) -> bool:
        with self._sensor_state_lock:
            ready_value = self.ready_value
            ready_received_at = self.ready_received_at
        return bool(
            ready_value
            and ready_received_at > 0.0
            and now - ready_received_at <= READY_STALE_SECONDS
        )

    def current_map_pose(self, now: float) -> tuple[tuple[float, float, float], dict[str, float]]:
        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        fatal_error, odom, _ = self._snapshot_odom_state()
        if fatal_error:
            raise SafetyAbort(f"invalid odometry: {fatal_error}")
        publisher_gid = self._qualify_odom_publisher(now)
        if odom is None:
            raise OdomAvailabilityRecheck(
                "normalized odometry has not produced a sample",
                self._odom_diagnostics(
                    now, None, publisher_gid=publisher_gid
                ),
            )
        receive_age = max(0.0, now - odom.received_at)
        if receive_age > ODOM_RECEIVE_STALE_SECONDS:
            raise OdomAvailabilityRecheck(
                "normalized odometry reception paused for "
                f"{receive_age:.3f} s (zero-hold threshold "
                f"{ODOM_RECEIVE_STALE_SECONDS:.2f} s)",
                self._odom_diagnostics(
                    now, odom, publisher_gid=publisher_gid
                ),
            )
        now_ns = self.node.get_clock().now().nanoseconds
        signed_odom_header_age = (now_ns - odom.stamp_ns) / 1.0e9
        if signed_odom_header_age > ODOM_HEADER_STALE_SECONDS:
            raise OdomAvailabilityRecheck(
                "normalized odometry header paused for "
                f"{signed_odom_header_age:.3f} s (zero-hold threshold "
                f"{ODOM_HEADER_STALE_SECONDS:.2f} s)",
                self._odom_diagnostics(
                    now,
                    odom,
                    header_age_s=max(0.0, signed_odom_header_age),
                    publisher_gid=publisher_gid,
                ),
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
            raise OdomAvailabilityRecheck(
                f"map-to-odom TF temporarily unavailable: {error}",
                self._odom_diagnostics(
                    now,
                    odom,
                    header_age_s=max(0.0, signed_odom_header_age),
                    publisher_gid=publisher_gid,
                ),
            ) from error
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
            "odom_age_s": receive_age,
            "odom_header_age_s": max(0.0, signed_odom_header_age),
            "odom_sequence": int(odom.sequence),
            "odom_stamp_ns": int(odom.stamp_ns),
            "odom_received_at_s": float(odom.received_at),
            "odom_publisher_gid": publisher_gid,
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
        if not self.enable_nav2_features or self.plan_pending or not self.planner_available():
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
        if self.PoseStamped is None:
            raise SafetyAbort("Nav2 pose construction is disabled for a direct route")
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
        callback_thread = getattr(self, "_callback_executor_thread", None)
        callback_executor = getattr(self, "_callback_executor", None)
        callback_stop = getattr(self, "_callback_executor_stop", None)
        if callback_thread is not None:
            callback_stop.set()
            callback_executor.wake()
            callback_thread.join(timeout=1.0)
            callback_executor.remove_node(self.node)
            callback_executor.shutdown(timeout_sec=1.0)
        if self.action_client is not None:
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


def _validate_direct_path_geometry(
    planned_from_pose: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
    path_points: tuple[tuple[float, float], ...],
) -> Optional[str]:
    """Revalidate the canonical direct line without any map-cell semantics."""

    try:
        expected = direct_route_points(planned_from_pose, goal_pose)
    except ValueError as error:
        return str(error)
    if tuple(path_points) != expected:
        return "direct path differs from its deterministic straight-line contract"
    return None


@dataclass
class RawPathSwitchState:
    """Qualify material raw-route changes without freezing ordinary refreshes."""

    active_key: tuple[str, Optional[str], Optional[str], bool] | None = None
    pending_key: tuple[str, Optional[str], Optional[str], bool] | None = None
    pending_since_s: float = 0.0
    pending_samples: int = 0
    pending_source_stamps: tuple[int, ...] | None = None

    @staticmethod
    def key(
        result: RawCloudDetourResult,
    ) -> tuple[str, Optional[str], Optional[str], bool]:
        side = result.selected_side if result.status == RAW_PATH_DETOUR else None
        candidate_name = (
            _raw_result_candidate_name(result)
            if result.status == RAW_PATH_DETOUR
            else None
        )
        return (
            str(result.status),
            side,
            candidate_name,
            _raw_result_endpoint_is_terminal(result),
        )

    def invalidate(self) -> None:
        self.active_key = None
        self.cancel_pending()

    def cancel_pending(self) -> None:
        """Discard an advisory alternative without revoking the active class."""

        self.pending_key = None
        self.pending_since_s = 0.0
        self.pending_samples = 0
        self.pending_source_stamps = None

    def observe(
        self,
        result: RawCloudDetourResult,
        now_s: float,
        source_stamps: tuple[int, ...] | None = None,
    ) -> tuple[bool, bool, bool]:
        """Return ``(install_path, hold_zero, material_switch)``.

        A stable direct/left/right classification is required before initial
        motion and before changing sides.  While a non-blocked alternative is
        pending, the caller may keep tracking the already installed route; its
        exact current/previous stopping sweeps remain the command authority.
        A BLOCKED result still revokes immediately.
        """

        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError("raw path observation time must be finite")
        if source_stamps is not None:
            if (
                not source_stamps
                or any(
                    isinstance(stamp, bool)
                    or not isinstance(stamp, int)
                    or stamp <= 0
                    for stamp in source_stamps
                )
            ):
                raise ValueError("raw path source stamps must be positive integers")
        key = self.key(result)
        if result.status == RAW_PATH_BLOCKED:
            # A blocked observation revokes the previously active route
            # class.  A later CLEAR/DETOUR must earn the full stopped,
            # two-sample qualification again; one clear sample must never
            # resume an old path immediately after an obstacle appeared.
            self.active_key = None
            self.pending_key = key
            self.pending_since_s = now
            self.pending_samples = 1
            self.pending_source_stamps = source_stamps
            return False, True, False
        if result.status not in (RAW_PATH_CLEAR_DIRECT, RAW_PATH_DETOUR):
            self.invalidate()
            return False, True, False
        if key == self.active_key:
            self.pending_key = None
            self.pending_since_s = 0.0
            self.pending_samples = 0
            self.pending_source_stamps = None
            return True, False, False
        if key != self.pending_key:
            self.pending_key = key
            self.pending_since_s = now
            self.pending_samples = 1
            self.pending_source_stamps = source_stamps
            return False, self.active_key is None, False
        if source_stamps is not None:
            if self.pending_source_stamps is None:
                self.pending_source_stamps = source_stamps
                return False, self.active_key is None, False
            if len(source_stamps) != len(self.pending_source_stamps):
                raise ValueError("raw path source stamp vector changed shape")
            if not all(
                current > previous
                for current, previous in zip(
                    source_stamps, self.pending_source_stamps
                )
            ):
                # Wall time alone is not a second observation.  Both the
                # MID-360 and RGB-D source frames must have advanced.
                return False, self.active_key is None, False
            self.pending_source_stamps = source_stamps
        self.pending_samples += 1
        changing_active_route = self.active_key is not None
        required_samples = (
            RAW_PATH_SWITCH_CONFIRM_SAMPLES
            if changing_active_route
            else RAW_PATH_INITIAL_CONFIRM_SAMPLES
        )
        required_seconds = (
            RAW_PATH_SWITCH_CONFIRM_SECONDS
            if changing_active_route
            else RAW_PATH_INITIAL_CONFIRM_SECONDS
        )
        confirmed = (
            self.pending_samples >= required_samples
            and now - self.pending_since_s >= required_seconds
        )
        if not confirmed:
            return False, not changing_active_route, False
        self.active_key = key
        self.pending_key = None
        self.pending_since_s = 0.0
        self.pending_samples = 0
        self.pending_source_stamps = None
        # The new geometry is installed now, but this switching cycle remains
        # a commanded zero.  Tracking starts on the next 20 Hz cycle.
        return True, True, True


@dataclass(frozen=True)
class ActiveRawPath:
    """One installed, snapshot-bound local prefix and its endpoint contract."""

    points_map: tuple[tuple[float, float], ...]
    endpoint_is_terminal: bool
    status: str
    selected_side: Optional[str]
    selected_candidate_name: Optional[str]
    selected_middle_gap: Optional[Mapping[str, Any]]
    evidence_digest: str
    snapshot_identity: str

    @property
    def commits_middle_gap(self) -> bool:
        return self.selected_middle_gap is not None

    @property
    def commits_raw_prefix(self) -> bool:
        """Every installed raw route is one map-fixed local motion lease."""

        return self.status in (RAW_PATH_CLEAR_DIRECT, RAW_PATH_DETOUR)


def _raw_result_candidate_name(result: RawCloudDetourResult) -> Optional[str]:
    """Return the exact selected candidate identity from planner evidence."""

    value = result.evidence.get("selected_candidate_name")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(
            "raw-cloud selected_candidate_name must be a non-empty string"
        )
    return value


def _raw_result_middle_gap(
    result: RawCloudDetourResult,
) -> Optional[Mapping[str, Any]]:
    """Validate and freeze the evidence that authorizes a middle-gap lease."""

    candidate_name = _raw_result_candidate_name(result)
    if candidate_name is None or not candidate_name.startswith("MIDDLE_GAP_"):
        return None
    if result.status != RAW_PATH_DETOUR:
        raise ValueError("a middle-gap candidate must have DETOUR status")
    payload = result.evidence.get("selected_middle_gap")
    if not isinstance(payload, Mapping):
        raise ValueError("middle-gap candidate lacks selected_middle_gap evidence")
    if payload.get("gap_id") != candidate_name:
        raise ValueError("middle-gap candidate identity does not match its evidence")
    try:
        raw_width_m = float(payload["raw_width_m"])
        required_width_m = float(payload["required_width_m"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "middle-gap width evidence is missing or malformed"
        ) from error
    if not (
        math.isfinite(raw_width_m)
        and math.isfinite(required_width_m)
        and raw_width_m > required_width_m > 0.0
    ):
        raise ValueError("middle-gap width evidence does not certify a passable gap")
    if (
        payload.get("certification_uses_all_support_qualified_raw_points")
        is not True
    ):
        raise ValueError("middle-gap candidate lacks all-raw-point certification")
    return MappingProxyType(dict(payload))


def _raw_result_endpoint_is_terminal(result: RawCloudDetourResult) -> bool:
    value = result.evidence.get("terminal_local_path", False)
    if not isinstance(value, bool):
        raise ValueError("raw-cloud terminal_local_path evidence must be boolean")
    return value


def _startup_observation_sweep_complete(planner: Any) -> bool:
    """Return the production sweep state without breaking legacy test doubles.

    Older/offline planner doubles do not expose the startup-observation
    contract.  They retain their historical behavior; the production planner
    advertises ``False`` until its raw-guarded left/right scan is complete.
    """

    return bool(getattr(planner, "startup_observation_sweep_complete", True))


def _goal_in_base_frame(
    current_pose: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
) -> tuple[float, float]:
    """Express the immutable map goal in the current FAST-LIO body frame."""

    if len(current_pose) != 3 or len(goal_pose) != 3 or not all(
        math.isfinite(float(value)) for value in (*current_pose, *goal_pose)
    ):
        raise ValueError("current and goal poses must be finite planar poses")
    dx = float(goal_pose[0]) - float(current_pose[0])
    dy = float(goal_pose[1]) - float(current_pose[1])
    cosine = math.cos(float(current_pose[2]))
    sine = math.sin(float(current_pose[2]))
    return (cosine * dx + sine * dy, -sine * dx + cosine * dy)


def _raw_path_to_map(
    current_pose: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
    result: RawCloudDetourResult,
) -> tuple[tuple[float, float], ...]:
    """Transform only the collision-checked raw prefix into the map frame."""

    if result.status not in (RAW_PATH_CLEAR_DIRECT, RAW_PATH_DETOUR):
        raise ValueError("a blocked raw-cloud decision has no executable path")
    if not result.raw_command_guard_required:
        raise ValueError("raw-cloud path tried to bypass the command guard")
    if len(result.path_base_xy) < 2:
        raise ValueError("raw-cloud planner returned fewer than two path points")
    cosine = math.cos(float(current_pose[2]))
    sine = math.sin(float(current_pose[2]))
    transformed: list[tuple[float, float]] = []
    for base_x, base_y in result.path_base_xy:
        map_point = (
            float(current_pose[0]) + cosine * float(base_x) - sine * float(base_y),
            float(current_pose[1]) + sine * float(base_x) + cosine * float(base_y),
        )
        if not transformed or math.dist(transformed[-1], map_point) > 1.0e-9:
            transformed.append(map_point)
    endpoint_is_terminal = _raw_result_endpoint_is_terminal(result)
    exact_goal = (float(goal_pose[0]), float(goal_pose[1]))
    if endpoint_is_terminal:
        if not transformed or math.dist(transformed[-1], exact_goal) > 1.0e-6:
            raise ValueError(
                "terminal raw-cloud prefix does not end at the exact goal"
            )
        # Normalize only the already-checked terminal endpoint; never append
        # an unchecked segment from a bounded local prefix to the distant goal.
        transformed[-1] = exact_goal
    if len(transformed) < 2 or not all(
        math.isfinite(value) for point in transformed for value in point
    ):
        raise ValueError("transformed raw-cloud path is empty or malformed")
    return tuple(transformed)


def _remaining_map_path_in_current_base(
    current_pose: tuple[float, float, float],
    map_path: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    """Project a map-fixed proposal to a current-base suffix beginning at zero."""

    if len(map_path) < 2:
        raise ValueError("map path requires at least two points")
    current_xy = (float(current_pose[0]), float(current_pose[1]))
    best_distance = math.inf
    best_segment = 0
    best_projection = map_path[0]
    for index, (first, second) in enumerate(zip(map_path, map_path[1:])):
        dx = float(second[0]) - float(first[0])
        dy = float(second[1]) - float(first[1])
        length_sq = dx * dx + dy * dy
        if length_sq <= 1.0e-18:
            continue
        ratio = min(
            1.0,
            max(
                0.0,
                (
                    (current_xy[0] - float(first[0])) * dx
                    + (current_xy[1] - float(first[1])) * dy
                )
                / length_sq,
            ),
        )
        projection = (
            float(first[0]) + ratio * dx,
            float(first[1]) + ratio * dy,
        )
        distance = math.dist(current_xy, projection)
        if distance < best_distance:
            best_distance = distance
            best_segment = index
            best_projection = projection
    suffix_map: list[tuple[float, float]] = [current_xy]
    if math.dist(suffix_map[-1], best_projection) > 1.0e-9:
        suffix_map.append(best_projection)
    for point in map_path[best_segment + 1 :]:
        normalized = (float(point[0]), float(point[1]))
        if math.dist(suffix_map[-1], normalized) > 1.0e-9:
            suffix_map.append(normalized)
    if len(suffix_map) < 2:
        return ()
    cosine = math.cos(float(current_pose[2]))
    sine = math.sin(float(current_pose[2]))
    base_path: list[tuple[float, float]] = [(0.0, 0.0)]
    for map_x, map_y in suffix_map[1:]:
        dx = map_x - current_xy[0]
        dy = map_y - current_xy[1]
        base_point = (cosine * dx + sine * dy, -sine * dx + cosine * dy)
        if math.dist(base_path[-1], base_point) > 1.0e-9:
            base_path.append(base_point)
    return tuple(base_path) if len(base_path) >= 2 else ()


class RawPathGeometryCertificateCache:
    """Reuse one exact immutable-snapshot path check within a control cycle.

    A snapshot strong reference prevents object-ID reuse. Full installed map
    vertices and every motion/geometry input must still match exactly; source
    stamps alone cannot identify the current-base point cloud. Mutable legacy
    snapshots are always recomputed.
    """

    def __init__(self) -> None:
        self._snapshot: QualifiedCollisionSnapshot | None = None
        self._key: tuple[Any, ...] | None = None
        self._result: RawCloudPathRevalidationResult | None = None

    def clear(self) -> None:
        self._snapshot = None
        self._key = None
        self._result = None

    def revalidate(
        self,
        *,
        snapshot: QualifiedCollisionSnapshot,
        path_map: tuple[tuple[float, float], ...],
        current_pose: tuple[float, float, float],
        previous_command: tuple[float, float, float],
        previous_mode: str,
        candidate_name: str,
        candidate_side: str | None,
    ) -> tuple[RawCloudPathRevalidationResult, bool, float]:
        started = time.perf_counter()
        source_stamps = _collision_source_stamp_token(snapshot, required=False)
        immutable_points = all(
            isinstance(points, np.ndarray) and not points.flags.writeable
            for points in snapshot.points_by_source.values()
        )
        key = (
            snapshot.identity, snapshot.odom_stamp_ns, snapshot.acquired_at_s,
            source_stamps,
            tuple((name, id(points)) for name, points in sorted(snapshot.points_by_source.items())),
            tuple(tuple(point) for point in path_map), tuple(current_pose),
            tuple(previous_command), previous_mode, candidate_name, candidate_side,
            G1_COLLISION_FOOTPRINT, G1_COLLISION_STOP_MODEL,
            G1_SELF_RETURN_EXCLUSION, G1_RAW_CLOUD_DETOUR_CONFIG,
        )
        cacheable = immutable_points and source_stamps is not None
        if (
            cacheable and self._snapshot is snapshot and key == self._key
            and self._result is not None
        ):
            return self._result, True, time.perf_counter() - started
        # Preserve all installed vertices. The rollout starts at base (0,0,0),
        # and its own projection/lookahead must see the same path as the tracker.
        cosine, sine = math.cos(current_pose[2]), math.sin(current_pose[2])
        base_path = tuple(
            (cosine * (x - current_pose[0]) + sine * (y - current_pose[1]),
             -sine * (x - current_pose[0]) + cosine * (y - current_pose[1]))
            for x, y in path_map
        )
        result = revalidate_raw_cloud_path(
            snapshot.points_by_source, base_path,
            footprint=G1_COLLISION_FOOTPRINT, stop_model=G1_COLLISION_STOP_MODEL,
            self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
            config=G1_RAW_CLOUD_DETOUR_CONFIG,
            initial_previous_command=previous_command,
            initial_previous_mode=previous_mode,
            candidate_name=candidate_name, candidate_side=candidate_side,
        )
        if cacheable:
            self._snapshot, self._key, self._result = snapshot, key, result
        else:
            self.clear()
        return result, False, time.perf_counter() - started


class LiveRawPrefixContinuation:
    """Keep a frozen successor and its evidence separate from the moving route."""

    def __init__(self) -> None:
        self.qualifier = RawPrefixContinuation()
        self.pending_candidate: ActiveRawPath | None = None
        self.pending_candidate_token: tuple[Any, ...] | None = None
        self.geometry_cache = RawPathGeometryCertificateCache()

    def reset(self) -> None:
        self.qualifier.reset()
        self.pending_candidate = None
        self.pending_candidate_token = None
        self.geometry_cache.clear()

    def observe(
        self,
        *,
        active: ActiveRawPath,
        candidate_result: RawCloudDetourResult,
        candidate_pose: tuple[float, float, float],
        current_pose: tuple[float, float, float],
        goal_pose: tuple[float, float, float],
        previous_command: tuple[float, float, float],
        previous_mode: str,
        current_snapshot: QualifiedCollisionSnapshot,
        now_s: float,
        require_exact_stamps: bool = True,
    ) -> tuple[ActiveRawPath | None, dict[str, Any]]:
        try:
            source_stamps = _collision_source_stamp_token(
                current_snapshot, required=require_exact_stamps
            )
        except (SafetyAbort, TypeError, ValueError) as error:
            self.reset()
            return None, {"reason": "successor_source_identity_unavailable",
                          "ready": False, "error_type": type(error).__name__}
        fresh = (
            0.0 <= now_s - current_snapshot.acquired_at_s
            <= COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS
        )
        if not fresh or (require_exact_stamps and source_stamps is None):
            self.reset()
            return None, {"reason": "fresh_dual_source_snapshot_required", "ready": False}
        candidate_valid = candidate_result.status in (
            RAW_PATH_CLEAR_DIRECT, RAW_PATH_DETOUR
        )
        try:
            candidate_path = (
                _raw_path_to_map(candidate_pose, goal_pose, candidate_result)
                if candidate_valid else None
            )
        except (SafetyAbort, TypeError, ValueError, OverflowError) as error:
            self.reset()
            return None, {"reason": "successor_candidate_geometry_unavailable",
                          "ready": False, "error_type": type(error).__name__}
        geometry_evidence: dict[str, Any] = {}

        def revalidate(frozen_map_path: tuple[tuple[float, float], ...]) -> bool:
            validation, reused, validation_duration = self.geometry_cache.revalidate(
                snapshot=current_snapshot, path_map=frozen_map_path,
                current_pose=current_pose, previous_command=previous_command,
                previous_mode=previous_mode,
                candidate_name=_raw_result_candidate_name(candidate_result) or candidate_result.status,
                candidate_side=candidate_result.selected_side,
            )
            geometry_evidence.update({
                "clear": validation.clear,
                "reason": validation.reason,
                "evidence_digest": validation.evidence_digest,
                "minimum_clearance_m": (
                    validation.minimum_clearance_m
                    if validation.minimum_clearance_m is not None
                    and math.isfinite(validation.minimum_clearance_m)
                    else None
                ),
                "snapshot_identity": current_snapshot.identity,
                "actual_previous_command": list(previous_command),
                "actual_previous_mode": previous_mode,
                "certified_map_path": [list(point) for point in frozen_map_path],
                "duration_s": validation_duration,
                "certificate_reused": reused,
            })
            return validation.clear

        decision = self.qualifier.observe(
            now_monotonic=now_s,
            active_identity=(active.snapshot_identity, active.evidence_digest),
            active_path_map=active.points_map,
            active_path_terminal=active.endpoint_is_terminal,
            current_pose=current_pose,
            goal_pose=goal_pose,
            previous_command=previous_command,
            previous_mode=previous_mode,
            candidate_path_map=candidate_path,
            candidate_status=candidate_result.status,
            candidate_side=candidate_result.selected_side,
            candidate_name=_raw_result_candidate_name(candidate_result),
            candidate_terminal=_raw_result_endpoint_is_terminal(candidate_result),
            source_stamps=source_stamps,
            observation_identity=current_snapshot.identity,
            revalidate=revalidate,
            dt_s=COMMAND_PERIOD_SECONDS,
        )
        evidence = dict(decision.evidence)
        evidence.update({
            "ready": decision.ready,
            "geometry": geometry_evidence,
            "raw_command_guard_required": True,
        })
        if not decision.pending:
            self.pending_candidate = None
            self.pending_candidate_token = None
            return None, evidence
        pending_identity = decision.evidence["candidate_observation_identity"]
        pending_token = (
            pending_identity, decision.path_map, decision.candidate_status,
            decision.candidate_side, decision.candidate_name, decision.candidate_terminal,
        )
        if pending_token != self.pending_candidate_token:
            self.pending_candidate_token = pending_token
            assert decision.path_map is not None
            self.pending_candidate = ActiveRawPath(
                points_map=decision.path_map,
                endpoint_is_terminal=bool(decision.candidate_terminal),
                status=decision.candidate_status,
                selected_side=decision.candidate_side,
                selected_candidate_name=decision.candidate_name,
                selected_middle_gap=_raw_result_middle_gap(candidate_result),
                evidence_digest=candidate_result.evidence_digest,
                snapshot_identity=current_snapshot.identity,
            )
        if not decision.ready:
            return None, evidence
        assert self.pending_candidate is not None
        evidence["frozen_candidate_digest"] = self.pending_candidate.evidence_digest
        evidence["frozen_candidate_snapshot_identity"] = self.pending_candidate.snapshot_identity
        digest = hashlib.sha256(json.dumps(
            {"candidate": self.pending_candidate.evidence_digest,
             "current_geometry": geometry_evidence.get("evidence_digest")},
            sort_keys=True, allow_nan=False,
        ).encode()).hexdigest()
        return replace(
            self.pending_candidate,
            evidence_digest=digest,
            snapshot_identity=current_snapshot.identity,
        ), evidence


def _revalidate_async_raw_plan_geometry(
    result: AsyncRawPlanningResult,
    *,
    now_s: float,
    current_pose_map: tuple[float, float, float],
    current_snapshot: QualifiedCollisionSnapshot,
    current_previous_command: tuple[float, float, float],
    current_previous_mode: str,
    goal_pose: tuple[float, float, float],
    require_exact_stamps: bool,
    geometry_cache: RawPathGeometryCertificateCache | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Recheck one worker-selected geometry item against the current raw join.

    The expensive candidate search remains asynchronous.  This bounded pass
    evaluates only the selected path or recovery primitive against every
    current support-qualified point.  It neither chooses a different route
    nor mutates a planner and never substitutes for the per-RPC guard.
    """

    request = result.request
    proposal_age_s = max(0.0, float(now_s) - request.snapshot.acquired_at_s)
    current_age_s = max(0.0, float(now_s) - current_snapshot.acquired_at_s)
    evidence: dict[str, Any] = {
        "required": True,
        "proposal_snapshot_identity": request.snapshot.identity,
        "current_snapshot_identity": current_snapshot.identity,
        "proposal_age_s": proposal_age_s,
        "current_snapshot_age_s": current_age_s,
        "command_snapshot_max_age_s": (
            COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS
        ),
        "raw_command_guard_still_required": True,
    }
    if current_age_s > COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS:
        reason = (
            f"current revalidation snapshot age {current_age_s:.3f} s exceeds "
            f"{COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS:.2f} s"
        )
        evidence.update({"outcome": "UNKNOWN", "reason": reason})
        return False, reason, evidence

    if proposal_age_s > RAW_ROUTE_PLAN_MAX_SNAPSHOT_AGE_SECONDS:
        try:
            proposal_stamps = _collision_source_stamp_token(
                request.snapshot, required=require_exact_stamps
            )
            current_stamps = _collision_source_stamp_token(
                current_snapshot, required=require_exact_stamps
            )
        except Exception as error:
            reason = f"current revalidation source identity unavailable: {error}"
            evidence.update({"outcome": "UNKNOWN", "reason": reason})
            return False, reason, evidence
        evidence["proposal_source_stamps"] = (
            None if proposal_stamps is None else list(proposal_stamps)
        )
        evidence["current_source_stamps"] = (
            None if current_stamps is None else list(current_stamps)
        )
        observations_advanced = bool(
            proposal_stamps is not None
            and current_stamps is not None
            and len(proposal_stamps) == len(current_stamps)
            and all(
                current > proposal
                for current, proposal in zip(current_stamps, proposal_stamps)
            )
        )
        if require_exact_stamps and not observations_advanced:
            reason = (
                "current revalidation requires newer MID-360 and RGB-D "
                "source generations"
            )
            evidence.update({"outcome": "UNKNOWN", "reason": reason})
            return False, reason, evidence

    recovery = result.recovery_decision
    if recovery is not None and recovery.selected is not None:
        method = getattr(
            result.recovery_planner, "revalidate_selected_primitive", None
        )
        if not callable(method):
            if proposal_age_s <= RAW_ROUTE_PLAN_MAX_SNAPSHOT_AGE_SECONDS:
                # Compatibility/offline planners predate the public helper.
                # Their result is still inside the original direct-use age
                # contract, so no stale-geometry exception is being made.
                evidence.update(
                    {
                        "kind": "selected_recovery_primitive",
                        "outcome": "CLEAR",
                        "reason": (
                            "legacy recovery result remains inside direct-use "
                            "snapshot age"
                        ),
                    }
                )
                return True, None, evidence
            reason = "active recovery planner lacks selected-primitive revalidation"
            evidence.update({"outcome": "UNKNOWN", "reason": reason})
            return False, reason, evidence
        try:
            candidate = method(
                recovery.selected,
                current_snapshot.points_by_source,
                _goal_in_base_frame(current_pose_map, goal_pose),
                previous_command=current_previous_command,
                footprint=G1_COLLISION_FOOTPRINT,
                stop_model=G1_COLLISION_STOP_MODEL,
                self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
            )
        except Exception as error:
            reason = (
                "selected recovery revalidation failed: "
                f"{type(error).__name__}: {error}"
            )
            evidence.update({"outcome": "UNKNOWN", "reason": reason})
            return False, reason, evidence
        candidate_evidence = candidate.as_dict()
        evidence.update(
            {
                "kind": "selected_recovery_primitive",
                "selected": candidate_evidence,
                "outcome": "CLEAR" if candidate.clear else "BLOCKED",
                "reason": candidate.reason,
            }
        )
        return candidate.clear, (None if candidate.clear else candidate.reason), evidence

    raw_result = result.raw_result
    if raw_result.evidence.get("classification") == "UNKNOWN_INPUT":
        reason = "worker raw route input contract was unknown"
        evidence.update({"outcome": "UNKNOWN", "reason": reason})
        return False, reason, evidence
    if raw_result.status == RAW_PATH_BLOCKED:
        # A blocked/no-selected-primitive result has no motion geometry to
        # authorize.  It may safely remain an advisory zero result.
        evidence.update(
            {
                "kind": "no_motion_blocked_result",
                "outcome": "CLEAR",
                "reason": "no motion geometry requires revalidation",
            }
        )
        return True, None, evidence
    try:
        map_path = _raw_path_to_map(request.pose_map, goal_pose, raw_result)
        current_base_path = _remaining_map_path_in_current_base(
            current_pose_map, map_path
        )
        if not current_base_path:
            evidence.update(
                {
                    "kind": "selected_raw_path",
                    "outcome": "CLEAR",
                    "reason": "selected path endpoint is already reached",
                }
            )
            return True, None, evidence
        cache = geometry_cache if geometry_cache is not None else RawPathGeometryCertificateCache()
        revalidation, certificate_reused, validation_duration = cache.revalidate(
            snapshot=current_snapshot, path_map=map_path,
            current_pose=current_pose_map,
            previous_command=current_previous_command,
            previous_mode=current_previous_mode,
            candidate_name=(
                _raw_result_candidate_name(raw_result) or raw_result.status
            ),
            candidate_side=raw_result.selected_side,
        )
    except Exception as error:
        reason = (
            "selected raw path revalidation failed: "
            f"{type(error).__name__}: {error}"
        )
        evidence.update({"outcome": "UNKNOWN", "reason": reason})
        return False, reason, evidence
    revalidation_evidence = revalidation.as_dict()
    evidence.update(
        {
            "kind": "selected_raw_path",
            "selected": revalidation_evidence,
            "outcome": "CLEAR" if revalidation.clear else "BLOCKED",
            "reason": revalidation.reason,
            "certified_map_path": [list(point) for point in map_path],
            "certificate_reused": certificate_reused,
            "duration_s": validation_duration,
        }
    )
    return (
        revalidation.clear,
        None if revalidation.clear else revalidation.reason,
        evidence,
    )


def _raw_path_trace_record(
    *,
    elapsed_s: float,
    result: RawCloudDetourResult,
    map_path: tuple[tuple[float, float], ...] | None,
    snapshot_metadata: dict[str, Any],
    installed: bool,
    hold_zero: bool,
    material_switch: bool,
) -> dict[str, Any]:
    """Create bounded, human-readable evidence for one live path refresh."""

    compact_candidates = []
    raw_candidates = result.evidence.get("candidates", ())
    if isinstance(raw_candidates, (list, tuple)):
        for candidate in raw_candidates[:12]:
            if not isinstance(candidate, Mapping):
                continue
            blocking_ids = candidate.get("blocking_cluster_ids", ())
            compact_candidates.append(
                {
                    "name": candidate.get("name"),
                    "side": candidate.get("side"),
                    "clear": candidate.get("clear"),
                    "minimum_clearance_m": candidate.get("minimum_clearance_m"),
                    "blocking_point_count": candidate.get("blocking_point_count"),
                    "blocking_cluster_ids": (
                        list(blocking_ids[:8])
                        if isinstance(blocking_ids, (list, tuple))
                        else []
                    ),
                    "tracking_rollout_completed": candidate.get(
                        "tracking_rollout_completed"
                    ),
                    "reason": candidate.get("reason"),
                }
            )

    compact_sources = {}
    raw_sources = result.evidence.get("sources", {})
    if isinstance(raw_sources, Mapping):
        for name, evidence in raw_sources.items():
            if isinstance(evidence, Mapping):
                compact_sources[str(name)] = {
                    key: evidence.get(key)
                    for key in (
                        "input_points",
                        "height_valid_points",
                        "retained_points",
                        "suppressed_points",
                        "removed_leg_points",
                        "removed_physical_body_points",
                    )
                    if key in evidence
                }

    return {
        "elapsed_s": float(elapsed_s),
        "status": result.status,
        "reason": result.reason,
        "selected_side": result.selected_side,
        "selected_candidate_name": _raw_result_candidate_name(result),
        "evidence_digest": result.evidence_digest,
        "installed": bool(installed),
        "hold_zero": bool(hold_zero),
        "material_switch": bool(material_switch),
        "path_point_count": len(map_path) if map_path is not None else 0,
        "path_map": [list(point) for point in map_path] if installed and map_path else [],
        "clusters": [cluster.as_dict() for cluster in result.clusters],
        "candidate_summary": compact_candidates,
        "source_support_summary": compact_sources,
        "middle_gap_search_summary": {
            key: result.evidence.get("middle_gap_search", {}).get(key)
            for key in (
                "enabled",
                "eligible_gap_count",
                "exact_certification_candidate_ids",
                "reason",
            )
            if isinstance(result.evidence.get("middle_gap_search", {}), Mapping)
            and key in result.evidence.get("middle_gap_search", {})
        },
        "stable_detour": dict(result.evidence.get("stable_detour", {})),
        "source_snapshot": dict(snapshot_metadata),
        "costmap_used": False,
        "raw_command_guard_required": True,
    }


def _active_recovery_probe_result(
    result: RawCloudDetourResult,
) -> RawCloudDetourResult:
    """Keep a stopped-start route probe from commanding a moving handoff.

    The long-horizon raw planner rolls out the forward/yaw tracker and cannot
    certify the lateral velocity of an active recovery primitive.  While that
    primitive is moving, the controller therefore evaluates the route only as
    a *prospective stopped-start* probe.  Until two fresh observations qualify
    the route and an acknowledged guarded zero has occurred, active recovery
    receives a conservative BLOCKED nominal result and independently
    re-certifies its own full-planar swept primitive.

    This is not a collision classification.  The prospective route status is
    retained explicitly in evidence so traces cannot mistake the stopped
    handoff contract for obstacle geometry.
    """

    if result.status == RAW_PATH_BLOCKED:
        return result
    evidence = {
        "schema_version": 1,
        "classification": RAW_PATH_BLOCKED,
        "reason": "stopped-start raw route is awaiting a guarded zero handoff",
        "prospective_stopped_route_status": result.status,
        "prospective_stopped_route_side": result.selected_side,
        "prospective_stopped_route_evidence_digest": result.evidence_digest,
        "terminal_local_path": False,
        "costmap_used": False,
        "raw_command_guard_required": True,
        "authority": "active_recovery_recertification_only",
    }
    digest = hashlib.sha256(
        json.dumps(
            evidence,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return RawCloudDetourResult(
        status=RAW_PATH_BLOCKED,
        reason=str(evidence["reason"]),
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=result.clusters,
        evidence=evidence,
        evidence_digest=digest,
    )


def _raw_route_entry_requires_bounded_reorientation(
    result: RawCloudDetourResult,
    goal_base_xy: tuple[float, float],
    *,
    previous_command: tuple[float, float, float] = (0.0, 0.0, 0.0),
    previous_mode: str = "track",
) -> bool:
    """Detect a raw route whose exact first tracker action is pure rotation.

    Ordinary route tracking has no maneuver lease.  A large initial heading
    change therefore belongs to ActiveLocalRecovery, which bounds and checks
    the whole turn (or selects a translation/arc into a safer turning pocket).
    """

    if result.status not in (RAW_PATH_CLEAR_DIRECT, RAW_PATH_DETOUR):
        return False
    if len(result.path_base_xy) < 2:
        return False
    command = tracking_command(
        (0.0, 0.0, 0.0),
        (float(goal_base_xy[0]), float(goal_base_xy[1]), 0.0),
        result.path_base_xy,
        previous_command=previous_command,
        previous_mode=previous_mode,
        dt_s=COMMAND_PERIOD_SECONDS,
        lookahead_m=LOOKAHEAD_M,
        path_endpoint_is_terminal=False,
    )
    return bool(
        command.mode == "rotate"
        and abs(command.vx_mps) <= 1.0e-12
        and abs(command.vy_mps) <= 1.0e-12
        and abs(command.omega_rad_s) > 1.0e-12
    )


def _source_observation_advanced_after_handoff(
    current_stamps: tuple[int, ...] | None,
    handoff_stamps: tuple[int, ...] | None,
    *,
    current_identity: str,
    handoff_identity: str | None,
    require_exact_stamps: bool,
) -> bool:
    """Require a post-zero sensor observation before installing a raw path."""

    if current_stamps is not None and handoff_stamps is not None:
        return bool(
            len(current_stamps) == len(handoff_stamps)
            and all(
                current > previous
                for current, previous in zip(current_stamps, handoff_stamps)
            )
        )
    if require_exact_stamps:
        return False
    # Offline compatibility sources may not expose ROS header stamps.  Their
    # frozen snapshot identity is still required to change, so re-reading one
    # test observation cannot manufacture a stopped replan.
    return bool(handoff_identity is None or current_identity != handoff_identity)


def _freeze_collision_snapshot_for_planning(
    snapshot: QualifiedCollisionSnapshot,
) -> QualifiedCollisionSnapshot:
    """Copy one raw join into immutable arrays owned only by a planner job."""

    if not isinstance(snapshot, QualifiedCollisionSnapshot):
        raise ValueError("asynchronous raw planning requires a qualified snapshot")
    frozen_points: dict[str, np.ndarray] = {}
    for source_name, points in snapshot.points_by_source.items():
        # Live acquisition already returns a uniquely owned, read-only array.
        # Reuse that immutable buffer instead of copying thousands of points a
        # second time on the 20 Hz command thread.  Compatibility/test inputs
        # that are writable or externally backed still receive an owned copy.
        if (
            isinstance(points, np.ndarray)
            and points.flags.owndata
            and not points.flags.writeable
        ):
            array = points
        else:
            array = np.array(points, copy=True)
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(
                f"raw planning source {source_name!r} must be an Nx3 array"
            )
        array.setflags(write=False)
        frozen_points[str(source_name)] = array
    frozen_metadata = {
        str(source_name): MappingProxyType(copy.deepcopy(dict(metadata)))
        for source_name, metadata in snapshot.source_metadata.items()
    }
    return QualifiedCollisionSnapshot(
        acquired_at_s=float(snapshot.acquired_at_s),
        odom_stamp_ns=int(snapshot.odom_stamp_ns),
        points_by_source=MappingProxyType(frozen_points),
        source_metadata=MappingProxyType(frozen_metadata),
        identity=str(snapshot.identity),
    )


@dataclass(frozen=True)
class AsyncRawPlanningRequest:
    """Immutable inputs for one advisory route/recovery computation."""

    sequence: int
    control_epoch: int
    submitted_at_s: float
    observation_time_s: float
    snapshot: QualifiedCollisionSnapshot
    pose_map: tuple[float, float, float]
    goal_base_xy: tuple[float, float]
    previous_command: tuple[float, float, float]
    previous_mode: str
    planner_previous_command: tuple[float, float, float]
    planner_previous_mode: str
    stopped_start_probe: bool
    recovery_command_context: bool
    recovery_lease_active: bool
    startup_sweep_pending: bool
    committed_prefix_status: str | None
    state_signature: tuple[Any, ...]
    route_identity: str


@dataclass(frozen=True)
class AsyncRawPlanningResult:
    """Worker result plus isolated next-state copies of both planners."""

    request: AsyncRawPlanningRequest
    raw_result: RawCloudDetourResult
    stable_planner: Any
    recovery_decision: ActiveRecoveryDecision | None
    recovery_planner: Any
    recovery_error: BaseException | None
    startup_sweep_complete_after_plan: bool
    raw_planning_duration_s: float
    total_planning_duration_s: float
    # Clusters from the exact current snapshot, before StableRawCloudDetour's
    # short temporal point consensus is applied.  Alpha-Beta memory consumes
    # only this tuple so accumulated planner evidence cannot manufacture a
    # moving/static observation.  The default keeps older offline fixtures
    # source-compatible; production always supplies the tuple explicitly.
    # ``None`` is reserved for older offline fixtures that do not expose the
    # split current-frame cluster tuple.  An empty tuple is meaningful: it is
    # a valid obstacle-free current observation and must never fall back to a
    # temporally persisted route-planner cluster.
    observation_clusters: tuple[Any, ...] | None = None
    route_entry_requires_bounded_reorientation: bool = False


def _async_shadow_observation_clusters(
    result: AsyncRawPlanningResult,
) -> tuple[Any, ...]:
    """Select exact current clusters without confusing empty with absent."""

    if result.observation_clusters is None:
        # Compatibility for pre-split offline fixtures only.  Production
        # `_compute_async_raw_plan` always supplies a tuple, including `()`
        # for a valid obstacle-free current sensor observation.
        return tuple(result.raw_result.clusters)
    return tuple(result.observation_clusters)


def _compute_async_raw_plan(
    request: AsyncRawPlanningRequest,
    stable_planner: Any,
    recovery_planner: Any,
) -> AsyncRawPlanningResult:
    """Run both expensive planners without touching live controller state."""

    planning_started = time.perf_counter()
    raw_result = stable_planner.plan(
        request.snapshot.points_by_source,
        request.goal_base_xy,
        current_pose_map=request.pose_map,
        observation_time_s=request.observation_time_s,
        observation_identity=request.snapshot.identity,
        footprint=G1_COLLISION_FOOTPRINT,
        stop_model=G1_COLLISION_STOP_MODEL,
        self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
        planner_config=G1_RAW_CLOUD_DETOUR_CONFIG,
        initial_previous_command=request.planner_previous_command,
        initial_previous_mode=request.planner_previous_mode,
        fixed_route_corridor=None,
    )
    observation_clusters = tuple(
        getattr(stable_planner, "last_current_snapshot_clusters", raw_result.clusters)
    )
    route_entry_requires_bounded_reorientation = (
        _raw_route_entry_requires_bounded_reorientation(
            raw_result,
            request.goal_base_xy,
            previous_command=request.planner_previous_command,
            previous_mode=request.planner_previous_mode,
        )
    )
    raw_duration_s = time.perf_counter() - planning_started
    planner_input_valid = (
        raw_result.evidence.get("classification") != "UNKNOWN_INPUT"
    )
    detour_upgrade_pending = bool(
        request.committed_prefix_status == RAW_PATH_CLEAR_DIRECT
        and raw_result.status == RAW_PATH_DETOUR
    )
    committed_prefix_retained = bool(
        request.committed_prefix_status is not None
        and planner_input_valid
        and not detour_upgrade_pending
        and not request.startup_sweep_pending
    )
    should_compute_recovery = bool(
        not committed_prefix_retained
        and (
            request.startup_sweep_pending
            or raw_result.status == RAW_PATH_BLOCKED
            or route_entry_requires_bounded_reorientation
            or request.recovery_lease_active
            or request.recovery_command_context
        )
    )
    recovery_decision: ActiveRecoveryDecision | None = None
    recovery_error: BaseException | None = None
    if should_compute_recovery:
        nominal_result = (
            raw_result
            if route_entry_requires_bounded_reorientation
            else (
                _active_recovery_probe_result(raw_result)
                if request.stopped_start_probe
                else raw_result
            )
        )
        try:
            recovery_decision = recovery_planner.plan(
                request.snapshot.points_by_source,
                request.goal_base_xy,
                current_pose_map=request.pose_map,
                observation_time_s=request.observation_time_s,
                observation_identity=request.snapshot.identity,
                route_identity=request.route_identity,
                nominal_result=nominal_result,
                footprint=G1_COLLISION_FOOTPRINT,
                stop_model=G1_COLLISION_STOP_MODEL,
                self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
                raw_detour_config=G1_RAW_CLOUD_DETOUR_CONFIG,
                previous_command=request.previous_command,
                preferred_side=(
                    raw_result.selected_side
                    if route_entry_requires_bounded_reorientation
                    and raw_result.status == RAW_PATH_DETOUR
                    and raw_result.selected_side in ("LEFT", "RIGHT")
                    else None
                ),
                fixed_route_corridor=None,
            )
        except Exception as error:  # re-raised only if recovery is consumed
            recovery_error = error
    return AsyncRawPlanningResult(
        request=request,
        raw_result=raw_result,
        observation_clusters=observation_clusters,
        route_entry_requires_bounded_reorientation=(
            route_entry_requires_bounded_reorientation
        ),
        stable_planner=stable_planner,
        recovery_decision=recovery_decision,
        recovery_planner=recovery_planner,
        recovery_error=recovery_error,
        startup_sweep_complete_after_plan=(
            _startup_observation_sweep_complete(recovery_planner)
        ),
        raw_planning_duration_s=raw_duration_s,
        total_planning_duration_s=time.perf_counter() - planning_started,
    )


class AsyncRawPlanningWorker:
    """One daemon planner thread with at most one outstanding immutable job.

    The planner inputs and state machines are private copies, so a controller
    shutdown may safely detach a wedged computation after a short bounded
    join.  A detached worker cannot publish a result back into a closed
    controller, and, because it is a daemon, it cannot hold process shutdown.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._result: AsyncRawPlanningResult | None = None
        self._error: BaseException | None = None
        self._closed = False

    @property
    def pending(self) -> bool:
        with self._lock:
            return self._thread is not None

    def _run(
        self,
        request: AsyncRawPlanningRequest,
        stable_planner: Any,
        recovery_planner: Any,
    ) -> None:
        result: AsyncRawPlanningResult | None = None
        error: BaseException | None = None
        try:
            result = _compute_async_raw_plan(
                request, stable_planner, recovery_planner
            )
        except BaseException as caught:  # delivered on the controller thread
            error = caught
        with self._lock:
            if not self._closed:
                self._result = result
                self._error = error

    def submit(
        self,
        request: AsyncRawPlanningRequest,
        stable_planner: Any,
        recovery_planner: Any,
    ) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("asynchronous raw planner is closed")
            if self._thread is not None:
                raise RuntimeError("an asynchronous raw plan is already outstanding")
        # The worker owns isolated state.  A rejected or stale result therefore
        # cannot mutate either live hysteresis machine.
        stable_fork = getattr(stable_planner, "fork", None)
        stable_copy = (
            stable_fork() if callable(stable_fork) else copy.deepcopy(stable_planner)
        )
        recovery_fork = getattr(recovery_planner, "fork_for_planning", None)
        recovery_copy = (
            recovery_fork()
            if callable(recovery_fork)
            else copy.deepcopy(recovery_planner)
        )
        thread = threading.Thread(
            target=self._run,
            args=(request, stable_copy, recovery_copy),
            name="g1-raw-route-planner",
            daemon=True,
        )
        with self._lock:
            # ``submit`` is controller-thread-only, but preserve the invariant
            # if a future caller ever races it with shutdown.
            if self._closed:
                raise RuntimeError("asynchronous raw planner is closed")
            if self._thread is not None:
                raise RuntimeError("an asynchronous raw plan is already outstanding")
            self._result = None
            self._error = None
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                raise

    def take_ready(self) -> AsyncRawPlanningResult | None:
        with self._lock:
            thread = self._thread
            if thread is None or thread.is_alive():
                return None
            result = self._result
            error = self._error
            self._thread = None
            self._result = None
            self._error = None
        # A finished thread requires no blocking wait; joining here only
        # releases its native bookkeeping before another job is admitted.
        thread.join(timeout=0.0)
        if error is not None:
            raise error
        if not isinstance(result, AsyncRawPlanningResult):
            raise RuntimeError("asynchronous raw planner returned an invalid result")
        return result

    def close(
        self, timeout_s: float = ASYNC_RAW_PLAN_SHUTDOWN_WAIT_SECONDS
    ) -> dict[str, Any]:
        """Close without allowing a planner fault to hang safe shutdown."""

        wait_s = max(0.0, float(timeout_s))
        with self._lock:
            self._closed = True
            thread = self._thread
            had_outstanding = thread is not None
        if thread is not None:
            thread.join(timeout=wait_s)
        detached = bool(thread is not None and thread.is_alive())
        with self._lock:
            # The target checks ``_closed`` before publishing.  Clear all
            # controller-visible references even when the daemon is detached.
            self._thread = None
            self._result = None
            self._error = None
        return {
            "had_outstanding": had_outstanding,
            "wait_limit_s": wait_s,
            "completed_within_limit": not detached,
            "detached_daemon": detached,
        }


def _raw_planning_state_signature(
    *,
    active_path: ActiveRawPath | None,
    committed_path: ActiveRawPath | None,
    active_recovery_key: str | None,
    stopped_handoff_pending: bool,
    raw_final_yaw_armed: bool,
    raw_path_unqualified: bool,
    switch_state: RawPathSwitchState,
) -> tuple[Any, ...]:
    """Capture only authority state whose change supersedes a planner job."""

    return (
        None
        if active_path is None
        else (
            active_path.snapshot_identity,
            active_path.status,
            active_path.selected_candidate_name,
        ),
        None
        if committed_path is None
        else (
            committed_path.snapshot_identity,
            committed_path.status,
            committed_path.selected_candidate_name,
        ),
        active_recovery_key,
        bool(stopped_handoff_pending),
        bool(raw_final_yaw_armed),
        bool(raw_path_unqualified),
        switch_state.active_key,
        switch_state.pending_key,
        switch_state.pending_samples,
        switch_state.pending_source_stamps,
    )


def _async_raw_plan_rejection_reason(
    result: AsyncRawPlanningResult,
    *,
    now_s: float,
    current_pose_map: tuple[float, float, float],
    current_previous_command: tuple[float, float, float],
    current_previous_mode: str,
    control_epoch: int,
    state_signature: tuple[Any, ...],
) -> str | None:
    """Reject stale/superseded advisory geometry before it reaches arbitration."""

    request = result.request
    age_s = max(0.0, float(now_s) - request.snapshot.acquired_at_s)
    if age_s > RAW_ROUTE_PLAN_STATE_MAX_AGE_SECONDS:
        return (
            f"planner-state age {age_s:.3f} s exceeds "
            f"{RAW_ROUTE_PLAN_STATE_MAX_AGE_SECONDS:.2f} s"
        )
    if int(control_epoch) != request.control_epoch:
        return "control safety epoch changed while planning"
    if tuple(state_signature) != request.state_signature:
        return "route/recovery authority changed while planning"
    if str(current_previous_mode) != request.previous_mode:
        return "last-command motion mode changed while planning"
    if any(
        abs(float(current) - requested) > 0.01
        for current, requested in zip(
            current_previous_command, request.previous_command
        )
    ):
        return "last-command velocity changed while planning"
    translation = math.hypot(
        float(current_pose_map[0]) - request.pose_map[0],
        float(current_pose_map[1]) - request.pose_map[1],
    )
    if translation > ASYNC_RAW_PLAN_MAX_POSE_DRIFT_M:
        return (
            f"pose moved {translation:.3f} m while planning; limit "
            f"{ASYNC_RAW_PLAN_MAX_POSE_DRIFT_M:.2f} m"
        )
    yaw_drift = abs(wrap_angle(float(current_pose_map[2]) - request.pose_map[2]))
    if yaw_drift > ASYNC_RAW_PLAN_MAX_YAW_DRIFT_RAD:
        return (
            f"pose yaw moved {math.degrees(yaw_drift):.2f} deg while planning; "
            f"limit {math.degrees(ASYNC_RAW_PLAN_MAX_YAW_DRIFT_RAD):.1f} deg"
        )
    return None


def _async_raw_plan_requires_current_revalidation(
    result: AsyncRawPlanningResult, *, now_s: float
) -> bool:
    """Return whether advisory geometry crossed its direct-use age window."""

    return bool(
        max(0.0, float(now_s) - result.request.snapshot.acquired_at_s)
        > RAW_ROUTE_PLAN_MAX_SNAPSHOT_AGE_SECONDS
    )


def _recovery_path_to_map(
    current_pose: tuple[float, float, float],
    primitive: RecoveryPrimitive,
) -> tuple[tuple[float, float], ...]:
    """Transform one fully swept/checkable local primitive for live display."""

    if not isinstance(primitive, RecoveryPrimitive) or not primitive.clear:
        raise ValueError("active recovery path requires one clear primitive")
    if len(primitive.path_base_xy) < 2:
        raise ValueError("active recovery primitive has no display path")
    cosine = math.cos(float(current_pose[2]))
    sine = math.sin(float(current_pose[2]))
    transformed = tuple(
        (
            float(current_pose[0]) + cosine * float(base_x) - sine * float(base_y),
            float(current_pose[1]) + sine * float(base_x) + cosine * float(base_y),
        )
        for base_x, base_y in primitive.path_base_xy
    )
    if not all(math.isfinite(value) for point in transformed for value in point):
        raise ValueError("active recovery path contains non-finite coordinates")
    return transformed


def _compat_collision_snapshot(
    source: Any, now: float
) -> QualifiedCollisionSnapshot:
    """Acquire one snapshot, retaining compatibility with offline fake sources."""

    acquire = getattr(source, "acquire_collision_snapshot", None)
    if callable(acquire):
        snapshot = acquire(now)
        if not isinstance(snapshot, QualifiedCollisionSnapshot):
            raise SafetyAbort("collision source returned an invalid snapshot")
        return snapshot

    # Offline/controller unit-test sources predate the split acquisition API.
    # Calling their guard first preserves their availability simulation, then
    # freezes the exact side-channel arrays instead of reading them later.
    source.collision_guard(now, 0.0, 0.0, 0.0, 0.0)
    raw_points = getattr(source, "last_collision_points_base", None)
    if not isinstance(raw_points, Mapping) or not raw_points:
        raise CollisionGuardAvailabilityRecheck(
            "offline collision source has no acquired raw point snapshot"
        )
    frozen_points: dict[str, np.ndarray] = {}
    for source_name, points in raw_points.items():
        frozen = np.array(points, dtype=np.float64, copy=True)
        frozen.setflags(write=False)
        frozen_points[str(source_name)] = frozen
    raw_metadata = getattr(source, "last_collision_snapshot_metadata", {})
    metadata = {
        str(source_name): dict(value)
        for source_name, value in raw_metadata.items()
        if isinstance(value, Mapping)
    }
    payload = {
        "compat": True,
        "acquired_at_s": float(now),
        "sources": metadata,
        "point_counts": {
            name: int(points.shape[0]) for name, points in frozen_points.items()
        },
    }
    identity = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return QualifiedCollisionSnapshot(
        acquired_at_s=float(now),
        odom_stamp_ns=0,
        points_by_source=MappingProxyType(frozen_points),
        source_metadata=MappingProxyType(
            {name: MappingProxyType(value) for name, value in metadata.items()}
        ),
        identity=identity,
    )


def _evaluate_compat_collision_snapshot(
    source: Any,
    snapshot: QualifiedCollisionSnapshot,
    now: float,
    vx_mps: float,
    omega_rad_s: float,
    previous_vx_mps: float,
    previous_omega_rad_s: float,
    *,
    vy_mps: float = 0.0,
    previous_vy_mps: float = 0.0,
) -> dict[str, Any]:
    """Evaluate the frozen snapshot, or delegate to a legacy test double."""

    _require_collision_snapshot_command_age(source, snapshot, now)

    evaluate = getattr(source, "evaluate_collision_snapshot", None)
    if callable(evaluate):
        if isinstance(source, NavigationSource):
            return evaluate(
                snapshot,
                vx_mps,
                omega_rad_s,
                previous_vx_mps,
                previous_omega_rad_s,
                vy_mps=vy_mps,
                previous_vy_mps=previous_vy_mps,
            )
        if abs(vy_mps) > 1.0e-12 or abs(previous_vy_mps) > 1.0e-12:
            try:
                return evaluate(
                    snapshot,
                    vx_mps,
                    omega_rad_s,
                    previous_vx_mps,
                    previous_omega_rad_s,
                    vy_mps=vy_mps,
                    previous_vy_mps=previous_vy_mps,
                )
            except TypeError as error:
                raise SafetyAbort(
                    "collision source cannot certify lateral velocity"
                ) from error
        return evaluate(
            snapshot,
            vx_mps,
            omega_rad_s,
            previous_vx_mps,
            previous_omega_rad_s,
        )
    if abs(vy_mps) > 1.0e-12 or abs(previous_vy_mps) > 1.0e-12:
        try:
            return source.collision_guard(
                now,
                vx_mps,
                omega_rad_s,
                previous_vx_mps,
                previous_omega_rad_s,
                vy_mps=vy_mps,
                previous_vy_mps=previous_vy_mps,
            )
        except TypeError as error:
            raise SafetyAbort(
                "collision source cannot certify lateral velocity"
            ) from error
    return source.collision_guard(
        now,
        vx_mps,
        omega_rad_s,
        previous_vx_mps,
        previous_omega_rad_s,
    )


def _require_collision_snapshot_command_age(
    source: Any,
    snapshot: QualifiedCollisionSnapshot,
    now: float,
) -> None:
    """Reject a frozen sensor join that is too old for the next RPC."""

    snapshot_age = max(0.0, float(now) - snapshot.acquired_at_s)
    if snapshot_age > COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS:
        last_guard = {
            "state": "UNKNOWN",
            "reason": (
                f"frozen collision snapshot aged {snapshot_age:.3f} s before RPC"
            ),
            "condition_kind": "TRANSIENT_AVAILABILITY",
            "recoverable": True,
            "snapshot_identity": snapshot.identity,
        }
        try:
            source.last_collision_guard = last_guard
        except (AttributeError, TypeError):
            pass
        raise CollisionGuardAvailabilityRecheck(last_guard["reason"])


def _refresh_collision_snapshot_for_command(
    source: Any,
    snapshot: QualifiedCollisionSnapshot,
    now: float,
) -> tuple[QualifiedCollisionSnapshot, dict[str, Any] | None]:
    """Refresh an aging exact-time join immediately before command guarding.

    Route planning and route selection remain untouched.  A replacement only
    supplies the final per-RPC swept-volume guard, which evaluates the chosen
    velocity against every point in the newly acquired raw MID-360/RGB-D join.
    Any acquisition or guard failure therefore keeps the existing fail-closed
    behavior.
    """

    snapshot_age_s = max(0.0, float(now) - snapshot.acquired_at_s)
    if snapshot_age_s <= COLLISION_SNAPSHOT_COMMAND_REFRESH_AGE_SECONDS:
        return snapshot, None

    # Legacy/offline sources expose only the monolithic ``collision_guard``
    # interface.  Calling it here would itself be an extra guard observation
    # and can perturb deterministic test doubles.  They retain the former
    # fail-closed age behavior; the live NavigationSource has the split,
    # side-effect-free acquisition API used by this refresh.
    if not callable(getattr(source, "acquire_collision_snapshot", None)):
        return snapshot, None

    refreshed = _compat_collision_snapshot(source, float(now))
    evidence = {
        "reason": "preserve_exact_time_authority_before_final_command_guard",
        "refresh_threshold_s": (
            COLLISION_SNAPSHOT_COMMAND_REFRESH_AGE_SECONDS
        ),
        "maximum_command_age_s": COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS,
        "prior_snapshot_identity": snapshot.identity,
        "prior_snapshot_age_s": snapshot_age_s,
        "refreshed_snapshot_identity": refreshed.identity,
        "refreshed_snapshot_age_s": max(
            0.0, float(now) - refreshed.acquired_at_s
        ),
        "same_sensor_join_identity": refreshed.identity == snapshot.identity,
    }
    return refreshed, evidence


def _collision_source_stamp_token(
    snapshot: QualifiedCollisionSnapshot,
    *,
    required: bool,
) -> tuple[int, ...] | None:
    """Return the raw cloud-pair identity used for stopped qualification."""

    stamps: list[int] = []
    for source_name in sorted(COLLISION_SOURCES):
        metadata = snapshot.source_metadata.get(source_name)
        stamp = metadata.get("stamp_ns") if isinstance(metadata, Mapping) else None
        if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp <= 0:
            if required:
                raise SafetyAbort(
                    f"qualified collision snapshot lacks positive {source_name} "
                    "source stamp"
                )
            return None
        stamps.append(stamp)
    return tuple(stamps)


def _shadow_sensor_observation_identity(
    snapshot: QualifiedCollisionSnapshot,
    *,
    required: bool,
) -> tuple[str, str, dict[str, int], dict[str, str]]:
    """Identify a unique raw sensor generation without odometry time.

    A collision-snapshot identity also contains the joined odometry stamp, so
    the same MID-360/RGB-D pair can receive a different snapshot identity on
    every controller cycle.  Counting those joins as new Alpha-Beta samples
    would manufacture confirmations and velocity.  Shadow memory is instead
    keyed by each raw publisher GID and message stamp.  Compatibility sources
    that do not expose ROS metadata fall back to their explicit snapshot ID.
    """

    source_stamps: dict[str, int] = {}
    publisher_gids: dict[str, str] = {}
    components: list[tuple[str, str, int]] = []
    for source_name in sorted(COLLISION_SOURCES):
        metadata = snapshot.source_metadata.get(source_name)
        stamp = metadata.get("stamp_ns") if isinstance(metadata, Mapping) else None
        raw_gid = (
            metadata.get("publisher_gid")
            if isinstance(metadata, Mapping)
            else None
        )
        gid = raw_gid if isinstance(raw_gid, str) else ""
        valid_stamp = bool(
            not isinstance(stamp, bool) and isinstance(stamp, int) and stamp > 0
        )
        valid_gid = bool(gid)
        if not (valid_stamp and (valid_gid or not required)):
            if required:
                raise ValueError(
                    "shadow obstacle observation lacks positive stamp/non-empty "
                    f"publisher GID for {source_name}"
                )
            identity = f"compat-snapshot:{snapshot.identity}"
            return identity, "compat_snapshot_identity", {}, {}
        assert isinstance(stamp, int)
        source_stamps[source_name] = stamp
        publisher_gids[source_name] = gid
        components.append((source_name, gid, stamp))
    encoded = json.dumps(
        components, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return (
        "raw-sources:" + hashlib.sha256(encoded).hexdigest(),
        "raw_source_gid_and_stamp_pair",
        source_stamps,
        publisher_gids,
    )


def _new_shadow_obstacle_memory_summary() -> dict[str, Any]:
    """Return the explicit zero-observation state for mission JSON evidence."""

    return {
        "authority": "shadow_only_no_motion_authority",
        "stores_raw_points": False,
        "unique_updates": 0,
        "duplicate_skips": 0,
        "discarded_plans_ingested": 0,
        "invalid_observation_skips": 0,
        "errors": 0,
        "last_observation_identity": None,
        "update_trigger": "completed_unique_raw_planning_sensor_generation",
        "deduplication_key": "raw_source_gid_and_stamp_pair",
    }


def _record_shadow_obstacle_observation(
    *,
    tracker: AlphaBetaObstacleTracker | None,
    snapshot: QualifiedCollisionSnapshot,
    clusters: tuple[Any, ...],
    pose_map: tuple[float, float, float],
    observation_time_s: float,
    processed_time_s: float,
    started_time_s: float,
    trace: dict[str, Any],
    planning_sequence: int | None,
    planning_result_outcome: str,
    discard_reason: str | None,
    last_observation_identity: str | None,
    seen_observation_identities: set[str],
    latest_tracks: tuple[dict[str, Any], ...],
    required_metadata: bool,
    observation_valid: bool = True,
) -> tuple[str | None, tuple[dict[str, Any], ...], int | None]:
    """Update diagnostic-only memory once per raw source generation.

    This function has no route, collision, or command output.  All failures
    are retained as trace evidence and deliberately return the prior memory
    snapshot unchanged.
    """

    if tracker is None:
        return last_observation_identity, latest_tracks, None
    summary = trace.setdefault(
        "obstacle_track_memory_summary",
        _new_shadow_obstacle_memory_summary(),
    )
    observation_sequence = len(trace.setdefault("obstacle_track_observations", [])) + 1
    event: dict[str, Any] = {
        "sequence": observation_sequence,
        "planning_sequence": planning_sequence,
        "planning_result_outcome": str(planning_result_outcome),
        "discard_reason": discard_reason,
        "collision_snapshot_identity": snapshot.identity,
        "collision_snapshot_odom_stamp_ns": int(snapshot.odom_stamp_ns),
        "observation_elapsed_s": float(observation_time_s) - started_time_s,
        "processed_elapsed_s": float(processed_time_s) - started_time_s,
        "processing_delay_s": max(
            0.0, float(processed_time_s) - float(observation_time_s)
        ),
        "pose_map": {
            "x": float(pose_map[0]),
            "y": float(pose_map[1]),
            "yaw": float(pose_map[2]),
        },
        "current_cluster_count": len(clusters),
        "current_cluster_source": (
            "exact_snapshot_before_temporal_persistence"
        ),
        "observation_valid": bool(observation_valid),
        "authority": "shadow_only_no_motion_authority",
        "stores_raw_points": False,
    }
    try:
        identity, basis, source_stamps, publisher_gids = (
            _shadow_sensor_observation_identity(
                snapshot, required=required_metadata
            )
        )
        event.update(
            {
                "observation_identity": identity,
                "identity_basis": basis,
                "source_stamps_ns": source_stamps,
                "publisher_gids": publisher_gids,
            }
        )
        if not observation_valid:
            event.update(
                {
                    "outcome": "invalid_observation_skipped",
                    "tracks": list(latest_tracks),
                    "error": None,
                }
            )
            summary["invalid_observation_skips"] += 1
            trace["obstacle_track_observations"].append(event)
            return last_observation_identity, latest_tracks, observation_sequence
        if identity in seen_observation_identities:
            event.update(
                {
                    "outcome": "duplicate_skipped",
                    "tracks": list(latest_tracks),
                    "error": None,
                }
            )
            summary["duplicate_skips"] += 1
            trace["obstacle_track_observations"].append(event)
            return last_observation_identity, latest_tracks, observation_sequence
        tracks = tuple(
            tracker.update(
                clusters,
                pose_map,
                observation_time_s=observation_time_s,
                observation_identity=identity,
            )
        )
        seen_observation_identities.add(identity)
        event.update({"outcome": "updated", "tracks": list(tracks), "error": None})
        summary["unique_updates"] += 1
        if planning_result_outcome == "discarded":
            summary["discarded_plans_ingested"] += 1
        summary["last_observation_identity"] = identity
        trace["obstacle_track_observations"].append(event)
        return identity, tracks, observation_sequence
    except Exception as error:
        event.update(
            {
                "outcome": "diagnostic_error",
                "tracks": list(latest_tracks),
                "error": _exception_evidence(error),
            }
        )
        summary["errors"] += 1
        trace["obstacle_track_observations"].append(event)
        return last_observation_identity, latest_tracks, observation_sequence


def _terminalize_visible_overlay(
    overlay: tuple[tuple[float, float], ...],
    reviewed_path: tuple[tuple[float, float], ...],
    goal_pose: tuple[float, float, float],
    *,
    route_terminal: bool,
) -> tuple[tuple[tuple[float, float], ...], bool]:
    """Bind a fully visible reviewed route to its exact requested goal.

    Nav2 may end a valid path at the center of the admitted goal cell.  The
    reviewed-plan contract already limits that endpoint snap to 0.10 m.  A
    local overlay is terminal when it reaches that reviewed path endpoint;
    replacing only the final point with the exact mission goal lets the
    normal frozen-grid revalidation check the short snapped segment too.
    """

    if (
        not route_terminal
        or len(overlay) < 2
        or len(reviewed_path) < 2
        or math.dist(overlay[-1], reviewed_path[-1]) > 1.0e-8
    ):
        return overlay, False
    return (*overlay[:-1], goal_pose[:2]), True


def _apply_proximity_translation_taper(
    velocity: tuple[float, float, float],
    collision_guard: Mapping[str, Any],
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Slow translation near the raw boundary without changing clearance.

    ``collision_guard`` was evaluated against the original, faster command,
    so sending the returned slower command is conservative.  Angular velocity
    is deliberately unchanged: the same exact swept-rotation guard remains
    responsible for turns, while this governor addresses full-speed arrival
    at a close obstacle before a route transition.
    """

    vx_mps, vy_mps, omega_rad_s = (float(value) for value in velocity)
    translation_speed = math.hypot(vx_mps, vy_mps)
    raw_clearance = collision_guard.get("nearest_clearance_m")
    if (
        translation_speed <= 1.0e-12
        or isinstance(raw_clearance, bool)
        or not isinstance(raw_clearance, (int, float))
        or not math.isfinite(float(raw_clearance))
    ):
        scale = 1.0
        reason = "no finite translational proximity constraint"
    else:
        clearance = float(raw_clearance)
        if clearance >= PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M:
            scale = 1.0
            reason = "outside proximity taper band"
        else:
            fraction = (
                clearance - PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M
            ) / (
                PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M
                - PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M
            )
            fraction = min(1.0, max(0.0, fraction))
            scale = PROXIMITY_TAPER_MINIMUM_TRANSLATION_SCALE + fraction * (
                1.0 - PROXIMITY_TAPER_MINIMUM_TRANSLATION_SCALE
            )
            reason = "translation tapered near exact raw collision boundary"
    tapered = (vx_mps * scale, vy_mps * scale, omega_rad_s)
    return tapered, {
        "active": scale < 1.0 - 1.0e-12,
        "reason": reason,
        "scale": scale,
        "nearest_residual_clearance_m": (
            float(raw_clearance)
            if isinstance(raw_clearance, (int, float))
            and not isinstance(raw_clearance, bool)
            and math.isfinite(float(raw_clearance))
            else None
        ),
        "minimum_residual_clearance_m": (
            PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M
        ),
        "full_speed_residual_clearance_m": (
            PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M
        ),
        "minimum_translation_scale": PROXIMITY_TAPER_MINIMUM_TRANSLATION_SCALE,
        "planned_velocity": [vx_mps, vy_mps, omega_rad_s],
        "sent_velocity": list(tapered),
        "clearance_contract_changed": False,
    }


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
        "command": {
            "vx": command.vx_mps,
            "vy": command.vy_mps,
            "omega": command.omega_rad_s,
        },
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


def _exception_evidence(error: BaseException) -> dict[str, str]:
    """Serialize a complete exception without relying on active except state."""

    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
    }


def _record_cleanup_error(
    trace: dict[str, Any], phase: str, error: BaseException
) -> None:
    trace.setdefault("cleanup_errors", []).append(
        {"phase": phase, **_exception_evidence(error)}
    )


def _finish_execution_safely(
    client: Any,
    source: Any,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    stop_request: OperatorStopRequest | None,
    preserve_primary: bool,
) -> None:
    """Send the redundant final zero without replacing a primary failure.

    A STOP request skips the three-second diagnostic observation window.  The
    five checked zero RPCs still run; if their native binding reports an error,
    the watchdog remains the independent fail-safe and the operator-stop
    result stays primary.  With no prior exception, a cleanup failure remains
    a genuine controller error after its full traceback is recorded.
    """

    pending_error: Exception | None = None
    trace["post_stop_samples"] = []
    try:
        base.planar.send_zero_burst(client, sleep=sleep)
    except Exception as error:
        _record_cleanup_error(trace, "final_zero_burst", error)
        pending_error = error

    operator_stop = bool(stop_request is not None and stop_request.requested)
    if not operator_stop:
        stopped_at = monotonic()
        while monotonic() - stopped_at < POST_STOP_OBSERVE_SECONDS:
            if stop_request is not None and stop_request.requested:
                operator_stop = True
                break
            try:
                source.poll(0.05)
                if stop_request is not None and stop_request.requested:
                    operator_stop = True
                    break
                pose, ages = source.current_map_pose(monotonic())
            except SafetyAbort:
                break
            except Exception as error:
                _record_cleanup_error(trace, "post_stop_observation", error)
                if pending_error is None:
                    pending_error = error
                break
            trace["post_stop_samples"].append(
                {
                    "elapsed_s": monotonic() - stopped_at,
                    "map_pose": {"x": pose[0], "y": pose[1], "yaw": pose[2]},
                    **ages,
                }
            )

    operator_stop = operator_stop or bool(
        stop_request is not None and stop_request.requested
    )
    if pending_error is not None and not preserve_primary and not operator_stop:
        raise pending_error


def execute_continuous_path(
    client: Any,
    source: NavigationSource,
    reviewed_plan: ReviewedPlan,
    mission_start: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
    max_duration_s: float,
    trace: dict[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stop_request: OperatorStopRequest | None = None,
) -> dict[str, Any]:
    """Execute only generation-bound frozen local horizons at 20 Hz."""

    ready_deadline = monotonic() + INITIAL_READY_TIMEOUT_SECONDS
    initial_pose = None
    initial_gate_error = "waiting for live pose and exact-time local-grid TF"
    while monotonic() < ready_deadline:
        if stop_request is not None:
            stop_request.raise_if_requested()
        source.poll(0.05)
        if stop_request is not None:
            stop_request.raise_if_requested()
        now = monotonic()
        if not source.planning_ready(now):
            continue
        try:
            initial_pose, _ = source.current_map_pose(now)
            source.local_motion_evidence(now)
        except SafetyAbort as error:
            initial_gate_error = str(error)
            continue
        break
    if initial_pose is None or not source.path_points:
        raise SafetyAbort(
            "initial navigation gate timed out: "
            f"ready={source.planning_ready(monotonic())}, "
            f"local_grid={source.local_grid_error or initial_gate_error}"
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
    next_fsm_check = started
    best_goal_distance = math.inf
    progress_watchdog = TranslationProgressWatchdog()
    command_count = 0
    previous_velocity = (0.0, 0.0, 0.0)
    owner = FrozenMotionSupervision()
    armed = owner.arm(
        now_s=started,
        mission_generation=reviewed_plan.review_request_generation,
        route_generation=reviewed_plan.route_generation,
        readiness_generation=1,
    )
    if armed.transition.gate is not CommandGate.FORCE_ZERO:
        raise SafetyAbort("rolling-horizon arm did not force the initial zero")
    active_stop_epoch = armed.transition.state.stop_epoch
    stable_recorded_epoch: int | None = None
    stopped_grid_floor = 0
    stopped_observed_floor = 0.0
    last_preview_attempt_stamp = 0
    last_certified_grid_stamp = 0
    preview_generation = 0
    source.reset_stationary_window()
    trace["initial_map_pose"] = {"x": initial_pose[0], "y": initial_pose[1], "yaw": initial_pose[2]}
    trace["rolling_horizon"] = {
        "released": True,
        "route_generation": reviewed_plan.route_generation,
        "mission_generation": reviewed_plan.review_request_generation,
        "global_route_mutable": False,
        "lethal_source_threshold": 100,
        "reverse_enabled": False,
    }

    def runtime_status(*, joined: bool, now_s: float) -> FrozenMotionRuntimeStatus:
        healthy = source.planning_ready(now_s)
        return FrozenMotionRuntimeStatus(
            readiness_ok=healthy,
            tf_ok=joined,
            health_ok=healthy,
            grid_fresh=joined,
            terminal_goal_confirmed=True,
        )

    def send_zero(label: str) -> None:
        nonlocal command_count, previous_velocity
        base.walk_safety._rpc_code(
            client.SetVelocity(0.0, 0.0, 0.0, WATCHDOG_SECONDS), label
        )
        command_count += 1
        previous_velocity = (0.0, 0.0, 0.0)

    def begin_stop_epoch(epoch: int) -> None:
        nonlocal active_stop_epoch, stable_recorded_epoch
        nonlocal stopped_grid_floor, stopped_observed_floor
        nonlocal last_preview_attempt_stamp
        if epoch == active_stop_epoch and stable_recorded_epoch is None:
            return
        active_stop_epoch = epoch
        stable_recorded_epoch = None
        stopped_grid_floor = 0
        stopped_observed_floor = 0.0
        last_preview_attempt_stamp = 0
        source.reset_stationary_window()

    try:
        while monotonic() < deadline:
            if stop_request is not None:
                stop_request.raise_if_requested()
            source.poll(0.0)
            if stop_request is not None:
                stop_request.raise_if_requested()
            now = monotonic()
            pose, ages = source.current_map_pose(now)
            best_goal_distance = min(
                best_goal_distance, math.dist(pose[:2], goal_pose[:2])
            )
            if now >= next_fsm_check:
                fsm_id, fsm_mode = base.require_running_fsm(client)
                trace.setdefault("fsm_samples", []).append(
                    {"elapsed_s": now - started, "fsm_id": fsm_id, "fsm_mode": fsm_mode}
                )
                next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS

            odometry = source.latest_odom_snapshot
            if odometry is None:
                raise SafetyAbort("normalized odometry disappeared")
            try:
                joined = source.local_motion_evidence(now)
                join_failure = ""
            except SafetyAbort as error:
                joined = None
                join_failure = str(error)

            phase = owner.supervisor_state.phase
            moving = phase in {MotionPhase.MOVING_CLEAR, MotionPhase.MOVING_DETOUR}
            if not moving:
                send_zero(f"rolling stop epoch {active_stop_epoch}")
                stopped, stable_duration, stop_reason = source.stopped_status(now)
                latest_grid_stamp = (
                    source.local_grid_snapshot.stamp_ns
                    if source.local_grid_snapshot is not None
                    else 0
                )
                if stable_recorded_epoch != active_stop_epoch:
                    zeroed = owner.record_zero(
                        now_s=now,
                        stop_epoch=active_stop_epoch,
                        zero_rpc_ack=True,
                        measured_speed_mps=odometry.measured_motion_speed_mps,
                        stable_stop_duration_s=(stable_duration if stopped else 0.0),
                        latest_grid_stamp_ns=latest_grid_stamp,
                    )
                    if zeroed.transition.state.stop_epoch != active_stop_epoch:
                        begin_stop_epoch(zeroed.transition.state.stop_epoch)
                    if zeroed.transition.state.stable_stop_certified:
                        stable_recorded_epoch = active_stop_epoch
                        stopped_grid_floor = latest_grid_stamp
                        stopped_observed_floor = now
                    if zeroed.transition.state.phase is MotionPhase.COMPLETE:
                        trace["final_map_pose"] = {
                            "x": pose[0], "y": pose[1], "yaw": pose[2],
                            "yaw_deg": math.degrees(pose[2]),
                        }
                        return {
                            "status": "success",
                            "reason": "terminal frozen horizon reached and stable zero certified",
                            "goal_distance_m": math.dist(pose[:2], goal_pose[:2]),
                            "yaw_error_rad": abs(wrap_angle(goal_pose[2] - pose[2])),
                            "command_count": command_count,
                        }
                if (
                    stable_recorded_epoch == active_stop_epoch
                    and joined is not None
                    and source.planning_ready(now)
                    and joined.snapshot.stamp_ns > stopped_grid_floor
                    and joined.snapshot.observed_at_s > stopped_observed_floor
                    and joined.snapshot.stamp_ns > last_preview_attempt_stamp
                ):
                    last_preview_attempt_stamp = joined.snapshot.stamp_ns
                    preview = compute_local_path_preview(
                        source.path_points,
                        joined.robot_pose_odom[:2],
                        joined.map_from_odom,
                        joined.local_grid,
                        CANONICAL_SAFETY_POLICY,
                        lethal_threshold=100,
                    )
                    trace.setdefault("local_previews", []).append(
                        {
                            "elapsed_s": now - started,
                            "grid_stamp_ns": joined.snapshot.stamp_ns,
                            "state": preview.state.value,
                            "reason": preview.reason,
                            "point_count": len(preview.overlay_path_map),
                        }
                    )
                    if preview.state in {LocalPreviewState.CLEAR, LocalPreviewState.DETOUR}:
                        overlay, terminal = _terminalize_visible_overlay(
                            preview.overlay_path_map,
                            source.path_points,
                            goal_pose,
                            route_terminal=reviewed_plan.terminal,
                        )
                        horizon = freeze_horizon(
                            overlay,
                            endpoint_kind=(
                                EndpointKind.TERMINAL_GOAL
                                if terminal
                                else EndpointKind.LOCAL_HORIZON
                            ),
                        )
                        preview_generation += 1
                        bound = owner.bind_stopped_horizon(
                            horizon,
                            preview_kind=(
                                PreviewKind.CLEAR
                                if preview.state is LocalPreviewState.CLEAR
                                else PreviewKind.DETOUR
                            ),
                            route_generation=reviewed_plan.route_generation,
                            readiness_generation=1,
                            global_costmap_stamp_ns=reviewed_plan.global_costmap_stamp_ns,
                            global_costmap_digest=reviewed_plan.global_costmap_fingerprint_sha256,
                            route_context_digest=reviewed_plan.route_context_digest,
                            terminal_goal_matches_mission=terminal,
                            mission_goal_pose=goal_pose,
                            local_grid_odom=joined.local_grid,
                            map_from_odom=joined.map_from_odom,
                            robot_pose_odom=joined.robot_pose_odom,
                            grid_stamp_ns=joined.snapshot.stamp_ns,
                            grid_tf_stamp_ns=joined.snapshot.stamp_ns,
                            robot_tf_stamp_ns=joined.snapshot.stamp_ns,
                            preview_generation=preview_generation,
                            observed_at_s=joined.snapshot.observed_at_s,
                            now_s=now,
                            runtime=runtime_status(joined=True, now_s=now),
                        )
                        nonce = bound.transition.issued_resume_nonce
                        if nonce:
                            resumed = owner.resume(
                                now_s=now + 1.0e-6,
                                resume_nonce=nonce,
                                runtime=runtime_status(joined=True, now_s=now),
                            )
                            if resumed.transition.state.phase in {
                                MotionPhase.MOVING_CLEAR,
                                MotionPhase.MOVING_DETOUR,
                            }:
                                last_certified_grid_stamp = joined.snapshot.stamp_ns
                                progress_watchdog = TranslationProgressWatchdog()
                                trace.setdefault("horizon_resumes", []).append(
                                    {
                                        "elapsed_s": now - started,
                                        "grid_stamp_ns": joined.snapshot.stamp_ns,
                                        "preview": preview.state.value,
                                        "terminal": terminal,
                                        "geometry_digest": horizon.geometry_digest,
                                    }
                                )
                            else:
                                begin_stop_epoch(resumed.transition.state.stop_epoch)
                        else:
                            begin_stop_epoch(bound.transition.state.stop_epoch)
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": owner.supervisor_state.phase.value,
                        "stop_reason": stop_reason,
                        "local_join_failure": join_failure,
                        "map_pose": {"x": pose[0], "y": pose[1], "yaw": pose[2]},
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue

            current_runtime = runtime_status(joined=joined is not None, now_s=now)
            if joined is not None and joined.snapshot.stamp_ns > last_certified_grid_stamp:
                preview_generation += 1
                decision = owner.refresh_and_track(
                    local_grid_odom=joined.local_grid,
                    map_from_odom=joined.map_from_odom,
                    robot_pose_odom=joined.robot_pose_odom,
                    grid_stamp_ns=joined.snapshot.stamp_ns,
                    grid_tf_stamp_ns=joined.snapshot.stamp_ns,
                    robot_tf_stamp_ns=joined.snapshot.stamp_ns,
                    preview_generation=preview_generation,
                    observed_at_s=joined.snapshot.observed_at_s,
                    now_s=now,
                    measured_speed_mps=joined.measured_speed_mps,
                    longitudinal_uncertainty_m=joined.longitudinal_uncertainty_m,
                    runtime=current_runtime,
                )
                last_certified_grid_stamp = joined.snapshot.stamp_ns
            else:
                decision = owner.control(
                    pose,
                    now_s=now,
                    measured_speed_mps=odometry.measured_motion_speed_mps,
                    longitudinal_uncertainty_m=odometry.longitudinal_uncertainty_m,
                    runtime=current_runtime,
                )

            command = decision.tracker_command
            proposal = decision.authorized_proposal
            if (
                decision.transition.gate is not CommandGate.ALLOW_PROPOSED
                or proposal is None
                or proposal is not decision.proposed
                or not decision.authorized_path_map
            ):
                send_zero("rolling-horizon force zero")
                begin_stop_epoch(decision.transition.state.stop_epoch)
                trace.setdefault("forced_stops", []).append(
                    {
                        "elapsed_s": now - started,
                        "reason": decision.transition.reason,
                        "local_join_failure": join_failure,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue
            assert command is not None
            if command.mode in {"horizon_stop", "arrived"}:
                endpoint = owner.endpoint_reached(
                    pose,
                    now_s=now + 1.0e-6,
                    runtime=current_runtime,
                )
                send_zero("frozen horizon endpoint")
                begin_stop_epoch(endpoint.transition.state.stop_epoch)
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue
            if progress_watchdog.evaluate(now, command.mode, command.goal_distance_m):
                raise SafetyAbort(
                    "stalled on a certified local horizon: less than "
                    f"{STALL_IMPROVEMENT_M:.3f} m progress in "
                    f"{STALL_WINDOW_SECONDS:.1f} active s"
                )
            velocity = (proposal.vx_mps, proposal.vy_mps, proposal.yaw_rate_rps)
            if velocity[1] != 0.0 or velocity[0] < 0.0:
                raise SafetyAbort("supervisor authorized lateral or reverse motion")
            try:
                collision_guard = source.collision_guard(
                    now,
                    velocity[0],
                    velocity[2],
                    previous_velocity[0],
                    previous_velocity[2],
                )
            except CollisionGuardRecheck as error:
                event = {
                    "elapsed_s": now - started,
                    **source.last_collision_guard,
                    "next_command_was_sent": False,
                    "forced_zero": True,
                }
                trace.setdefault("collision_stop_events", []).append(event)
                send_zero("raw collision guard forced stopped recheck")
                stopped_for_collision = owner.control(
                    pose,
                    now_s=now + 1.0e-6,
                    measured_speed_mps=odometry.measured_motion_speed_mps,
                    longitudinal_uncertainty_m=(
                        odometry.longitudinal_uncertainty_m
                    ),
                    runtime=runtime_status(joined=False, now_s=now),
                )
                begin_stop_epoch(
                    stopped_for_collision.transition.state.stop_epoch
                )
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": owner.supervisor_state.phase.value,
                        "stop_reason": str(error),
                        "local_join_failure": join_failure,
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue
            except SafetyAbort:
                trace["collision_stop_event"] = {
                    "elapsed_s": now - started,
                    **source.last_collision_guard,
                    "next_command_was_sent": False,
                }
                raise
            if stop_request is not None:
                stop_request.raise_if_requested()
            base.walk_safety._rpc_code(
                client.SetVelocity(*velocity, WATCHDOG_SECONDS),
                f"certified frozen-horizon request {command_count + 1}",
            )
            command_count += 1
            progress_watchdog.mark_sent(command.mode, command.vx_mps)
            previous_velocity = velocity
            sample = _sample_record(now - started, pose, command, source, ages)
            sample.update(
                {
                    "phase": decision.transition.state.phase.value,
                    "grid_stamp_ns": last_certified_grid_stamp,
                    "geometry_digest": decision.active_evidence.geometry_digest,
                    "certificate_digest": decision.active_evidence.path_digest,
                    "collision_guard": collision_guard,
                    "active_translation_no_progress_s": progress_watchdog.age_s(now),
                }
            )
            trace["samples"].append(sample)
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)
        raise SafetyAbort(
            f"mission timeout after {max_duration_s:.1f} s; best goal distance "
            f"{best_goal_distance:.3f} m"
        )
    finally:
        _finish_execution_safely(
            client,
            source,
            trace,
            monotonic=monotonic,
            sleep=sleep,
            stop_request=stop_request,
            preserve_primary=sys.exc_info()[0] is not None,
        )


def execute_raw_guarded_reviewed_path(
    client: Any,
    source: NavigationSource,
    mission_start: tuple[float, float, float],
    goal_pose: tuple[float, float, float],
    max_duration_s: float,
    trace: dict[str, Any],
    *,
    route_terminal: bool = True,
    direct_route: bool = False,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stop_request: OperatorStopRequest | None = None,
) -> dict[str, Any]:
    """Track the reviewed route continuously under both raw collision guards.

    Direct mode restores the earlier receding-route behavior without Nav2 or a
    costmap: fresh FAST-LIO x/y/yaw and exact-time MID-360/RGB-D points rebuild
    a direct or bounded detour path at a bounded ~3.3 Hz.  CLEAR_DIRECT advances live; an
    installed DETOUR remains map-fixed until a stopped horizon/material change
    so a relative offset cannot ratchet sideways.  Initial motion and every
    installed material switch are qualified while stopped; a merely pending
    non-blocked alternative does not interrupt the still-guarded incumbent.
    The independent raw stopping sweep runs immediately before every velocity
    RPC, so route generation can never bypass a missing, stale, malformed, or
    colliding sensor source.
    """

    if not isinstance(route_terminal, bool):
        raise ValueError("route_terminal must be boolean")
    if not isinstance(direct_route, bool):
        raise ValueError("direct_route must be boolean")
    if direct_route and not route_terminal:
        raise ValueError("a direct route must be terminal")

    ready_deadline = monotonic() + RAW_INITIAL_READY_TIMEOUT_SECONDS
    next_wait_report = monotonic()
    initial_pose = None
    initial_pose_ages: dict[str, Any] = {}
    initial_guard: dict[str, Any] | None = None
    initial_collision_snapshot: QualifiedCollisionSnapshot | None = None
    initial_error = "waiting for live pose and raw collision sources"
    initial_odom_qualification = OdomQualificationWindow()
    while monotonic() < ready_deadline:
        if stop_request is not None:
            stop_request.raise_if_requested()
        source.poll(0.05)
        if stop_request is not None:
            stop_request.raise_if_requested()
        now = monotonic()
        try:
            initial_pose, initial_pose_ages = source.current_map_pose(now)
        except OdomAvailabilityRecheck as error:
            initial_error = str(error)
            initial_pose = None
            initial_pose_ages = dict(error.diagnostics)
            initial_odom_qualification.reset()
            if now >= next_wait_report:
                remaining = max(0.0, ready_deadline - now)
                print(
                    "[MOTION WAIT] No command yet; waiting for live pose and "
                    f"both raw guards ({remaining:.1f} s timeout): {initial_error}",
                    flush=True,
                )
                next_wait_report = now + 1.0
            continue
        if not initial_odom_qualification.observe(
            initial_pose_ages,
            allow_compatibility_bypass=not isinstance(source, NavigationSource),
        ):
            qualification = initial_odom_qualification.as_dict()
            initial_error = (
                "qualifying advancing odometry before motion: "
                f"{qualification['sample_count']}/"
                f"{qualification['required_sample_count']} samples, "
                f"span {qualification['span_s']:.3f}/"
                f"{qualification['required_span_s']:.2f} s"
            )
            initial_pose = None
            if now >= next_wait_report:
                remaining = max(0.0, ready_deadline - now)
                print(
                    "[MOTION WAIT] No command yet; waiting for live pose and "
                    f"both raw guards ({remaining:.1f} s timeout): {initial_error}",
                    flush=True,
                )
                next_wait_report = now + 1.0
            continue
        try:
            initial_collision_snapshot = _compat_collision_snapshot(source, now)
            initial_guard = _evaluate_compat_collision_snapshot(
                source,
                initial_collision_snapshot,
                now,
                0.0,
                0.0,
                0.0,
                0.0,
            )
        except CollisionGuardRecheck as error:
            initial_error = str(error)
            initial_pose = None
            if now >= next_wait_report:
                remaining = max(0.0, ready_deadline - now)
                print(
                    "[MOTION WAIT] No command yet; waiting for live pose and "
                    f"both raw guards ({remaining:.1f} s timeout): {initial_error}",
                    flush=True,
                )
                next_wait_report = now + 1.0
            continue
        break
    if (
        initial_pose is None
        or initial_guard is None
        or initial_collision_snapshot is None
        or not source.path_points
    ):
        raise SafetyAbort(
            "initial raw-guard navigation gate timed out: " + initial_error
        )
    trace["initial_odom_qualification"] = {
        **initial_odom_qualification.as_dict(),
        "receive_limit_s": ODOM_QUALIFY_RECEIVE_SECONDS,
        "header_limit_s": ODOM_QUALIFY_HEADER_SECONDS,
    }

    planned_from = source.path_planned_from or initial_pose
    path_failure = (
        _validate_direct_path_geometry(planned_from, goal_pose, source.path_points)
        if direct_route
        else _validate_path_geometry(
            mission_start,
            planned_from,
            goal_pose,
            source.path_points,
        )
    )
    if path_failure is not None:
        raise SafetyAbort(path_failure)
    initial_path_snap = math.hypot(
        source.path_points[0][0] - initial_pose[0],
        source.path_points[0][1] - initial_pose[1],
    )
    if initial_path_snap > 0.15:
        raise SafetyAbort(
            f"reviewed path starts {initial_path_snap:.3f} m from live pose"
        )

    base.require_running_fsm(client)
    started = monotonic()
    deadline = started + max_duration_s
    next_send = started
    next_fsm_check = started
    previous = (0.0, 0.0, 0.0)
    # A stopped controller is not a rotate lease.  Treating every unrelated
    # hold as ``rotate`` applied the 10-degree rotate-exit hysteresis after
    # sensor/route pauses and forced avoidable stop-turn-go cycles.
    previous_mode = "track"
    arrival_started: Optional[float] = None
    best_goal_distance = math.inf
    progress_watchdog = TranslationProgressWatchdog()
    final_yaw_response_watchdog = FinalYawResponseWatchdog()
    command_count = 0
    first_nonzero_reported = False
    raw_hold_active = False
    raw_clear_since: float | None = started - RAW_CLEAR_RESUME_SECONDS
    next_raw_path_replan = started
    next_raw_block_report = started
    raw_path_switch = RawPathSwitchState() if direct_route else None
    stable_raw_planner = (
        StableRawCloudDetourPlanner(
            G1_STABLE_RAW_CLOUD_DETOUR_CONFIG,
            snapshot_planner=plan_raw_cloud_detour,
        )
        if direct_route
        else None
    )
    obstacle_track_shadow = (
        AlphaBetaObstacleTracker(G1_ALPHA_BETA_TRACK_CONFIG)
        if direct_route
        else None
    )
    last_shadow_observation_identity: str | None = None
    seen_shadow_observation_identities: set[str] = set()
    latest_shadow_tracks: tuple[dict[str, Any], ...] = ()
    latest_shadow_observation_sequence: int | None = None
    active_recovery_planner = (
        ActiveLocalRecoveryPlanner(G1_ACTIVE_LOCAL_RECOVERY_CONFIG)
        if direct_route
        else None
    )
    raw_planning_worker = (
        AsyncRawPlanningWorker()
        if direct_route and isinstance(source, NavigationSource)
        else None
    )
    raw_planning_sequence = 0
    raw_planning_control_epoch = 0
    async_raw_plan_result: AsyncRawPlanningResult | None = None
    async_raw_plan_revalidation: dict[str, Any] | None = None
    active_recovery_decision: ActiveRecoveryDecision | None = None
    # A recovery lease is identified by its semantic maneuver.  Goal-directed
    # vx/vy values are recomputed from every fresh pose, so using the floats as
    # identity restarted the *same* DIRECT lease every ~0.3 s and inserted a
    # zero between gait fragments.  A true direction/mode change still gets a
    # guarded zero, while the exact 20 Hz raw sweep checks every updated
    # command independently.
    active_recovery_key: str | None = None
    # Keep one recovery preview fixed in map coordinates for the duration of
    # its maneuver lease.  Rebuilding the same body-relative preview from each
    # new pose made the dashboard appear to ratchet even when the commanded
    # primitive had not changed.
    active_recovery_map_path: tuple[tuple[float, float], ...] | None = None
    # A full-planar recovery command may never be passed into the
    # forward/yaw-only long-horizon rollout.  A qualified prospective route
    # first causes one exact guarded zero; only a newer frozen sensor
    # observation may then install a path planned from the stopped contract.
    stopped_raw_handoff_pending = False
    stopped_raw_handoff_source_stamps: tuple[int, ...] | None = None
    stopped_raw_handoff_snapshot_identity: str | None = None
    direct_route_identity = (
        hashlib.sha256(
            json.dumps(
                {
                    "planned_from": list(planned_from),
                    "goal": list(goal_pose),
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if direct_route
        else None
    )
    raw_path_unqualified = bool(direct_route)
    active_raw_path: ActiveRawPath | None = None
    # Every qualified raw prefix is a map-fixed motion lease.  The
    # long-horizon classifier keeps running for evidence, but ordinary
    # CLEAR/DETOUR/BLOCKED class flicker cannot replace this already certified
    # prefix. After 75% measured progress, a frozen successor can qualify for
    # a moving handoff; the exact command guard remains the immediate veto.
    committed_raw_prefix: ActiveRawPath | None = None
    raw_prefix_continuation = LiveRawPrefixContinuation()
    # Raw-cloud candidates are certified with the exact tracker in
    # nonterminal mode.  Do not enable its final-yaw blend while translating:
    # first reach the checked XY endpoint and acknowledge one guarded zero,
    # then arm the in-place final-yaw phase.
    raw_final_yaw_armed = False
    trace["initial_map_pose"] = {
        "x": initial_pose[0],
        "y": initial_pose[1],
        "yaw": initial_pose[2],
    }
    trace["execution_authority"] = {
        "mode": (
            "costmap_free_receding_raw_cloud_route"
            if direct_route
            else "reviewed_route_with_per_command_raw_collision_guard"
        ),
        "route_kind": "operator_direct" if direct_route else "planner_reviewed",
        "planner_used": not direct_route,
        "costmap_used": not direct_route,
        "local_prefix_runtime_gate": False,
        "local_prefix_role": (
            "costmap_free_raw_cloud_receding_path"
            if direct_route
            else "stopped_detour_planning_only"
        ),
        "route_refresh_period_s": (
            RAW_PATH_REPLAN_PERIOD_SECONDS if direct_route else None
        ),
        "route_planning_execution": (
            "single_outstanding_background_immutable_snapshot"
            if raw_planning_worker is not None
            else "synchronous_offline_compatibility"
        ),
        "route_planning_blocks_20hz_command_loop": False,
        "runtime_path_topic": RAW_PATH_TOPIC if direct_route else None,
        "raw_path_states": (
            [
                RAW_PATH_CLEAR_DIRECT,
                RAW_PATH_DETOUR,
                "ACTIVE_RECOVERY",
                RAW_PATH_BLOCKED,
            ]
            if direct_route
            else []
        ),
        "raw_prefix_commitment": (
            "map_fixed_until_certified_75pct_successor_endpoint_or_guard_veto"
            if direct_route
            else None
        ),
        "raw_route_plan_snapshot_max_age_s": (
            RAW_ROUTE_PLAN_MAX_SNAPSHOT_AGE_SECONDS if direct_route else None
        ),
        "per_command_snapshot_max_age_s": (
            COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS
        ),
        "command_boundary_snapshot_refresh_age_s": (
            COLLISION_SNAPSHOT_COMMAND_REFRESH_AGE_SECONDS
        ),
        "command_boundary_snapshot_refresh_role": (
            "guard_only_no_route_choice_authority"
        ),
        "advisory_route_class_flicker_replaces_committed_prefix": False,
        "obstacle_track_memory": {
            "enabled": bool(direct_route),
            "authority": "shadow_only_no_motion_authority",
            "stores_raw_points": False,
            "update_trigger": "completed_unique_raw_planning_sensor_generation",
            "deduplication_key": "raw_source_gid_and_stamp_pair",
            "cluster_source": "exact_snapshot_before_temporal_persistence",
            "alpha": G1_ALPHA_BETA_TRACK_CONFIG.alpha,
            "beta": G1_ALPHA_BETA_TRACK_CONFIG.beta,
            "config": asdict(G1_ALPHA_BETA_TRACK_CONFIG),
            "classification": "UNKNOWN_STATIC_MOVING_hysteresis",
            "fresh_raw_command_veto_unchanged": True,
        },
        "proximity_translation_speed_governor": {
            "enabled": bool(direct_route),
            "minimum_residual_clearance_m": (
                PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M
            ),
            "full_speed_residual_clearance_m": (
                PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M
            ),
            "minimum_translation_scale": (
                PROXIMITY_TAPER_MINIMUM_TRANSLATION_SCALE
            ),
            "clearance_contract_changed": False,
        },
        "raw_sources": sorted(COLLISION_SOURCES),
        "physical_collision_profile": {
            "height_m": G1_COLLISION_FOOTPRINT.physical_body_height_m,
            "width_m": G1_COLLISION_FOOTPRINT.physical_body_width_m,
            "fore_aft_depth_m": (
                G1_COLLISION_FOOTPRINT.physical_body_fore_aft_depth_m
            ),
            "gait_margin_m": G1_COLLISION_FOOTPRINT.gait_margin_m,
            "balance_margin_m": G1_COLLISION_FOOTPRINT.balance_margin_m,
            "pose_lateral_margin_m": (
                G1_COLLISION_STOP_MODEL.pose_lateral_margin_m
            ),
            "pose_longitudinal_margin_m": (
                G1_COLLISION_STOP_MODEL.pose_longitudinal_margin_m
            ),
            "planned_residual_clearance_m": (
                G1_RAW_CLOUD_DETOUR_CONFIG.required_clearance_m
            ),
            "planned_physical_side_clearance_m": (
                G1_PLANNED_PHYSICAL_SIDE_CLEARANCE_M
            ),
            "minimum_two_obstacle_gap_m": G1_MINIMUM_TWO_OBSTACLE_GAP_M,
            "outside_turn_physical_clearance_m": (
                G1_OUTSIDE_TURN_PHYSICAL_CLEARANCE_M
            ),
            "maximum_requested_physical_clearance_m": 0.20,
            "pure_rotation_measured_accumulated_drift_m": 0.14,
            "pure_rotation_extra_residual_clearance_m": (
                G1_ROTATION_COMMAND_REQUIRED_CLEARANCE_M
                - G1_COMMAND_REQUIRED_CLEARANCE_M
            ),
            "pure_rotation_only_extra_reserve": True,
            "ground_rejection_height_m": (
                G1_COLLISION_FOOTPRINT.ground_rejection_clearance_m
            ),
        },
        "raw_clear_resume_hold_s": RAW_CLEAR_RESUME_SECONDS,
        "raw_availability_lapse_policy": "zero_hold_reacquire",
        "raw_hard_contract_policy": "abort",
        "odometry_lapse_policy": "zero_hold_stable_reacquire",
        "odometry_active_receive_hold_s": ODOM_RECEIVE_STALE_SECONDS,
        "odometry_active_header_hold_s": ODOM_HEADER_STALE_SECONDS,
        "odometry_reacquire_receive_s": ODOM_QUALIFY_RECEIVE_SECONDS,
        "odometry_reacquire_header_s": ODOM_QUALIFY_HEADER_SECONDS,
        "odometry_reacquire_samples": ODOM_QUALIFY_SAMPLE_COUNT,
        "odometry_reacquire_span_s": ODOM_QUALIFY_SPAN_SECONDS,
        "odometry_no_advance_abort_s": ODOM_NO_ADVANCE_ABORT_SECONDS,
        "odometry_reacquire_abort_s": ODOM_REACQUIRE_ABORT_SECONDS,
        "fixed_route_corridor_limit_m": None,
        "global_movement_domain": "unrestricted_finite_map_goal",
        "local_certification_horizon_m": (
            G1_RAW_CLOUD_DETOUR_CONFIG.lookahead_m if direct_route else None
        ),
        "active_planar_recovery": bool(direct_route),
        "raw_planner_recovery_start_contract": (
            "prospective_stopped_start_only" if direct_route else None
        ),
        "recovery_to_raw_route_handoff": (
            "guarded_zero_then_newer_both_source_snapshot" if direct_route else None
        ),
        "active_recovery_commands": (
            ["forward", "lateral_left", "lateral_right", "reverse", "rotate"]
            if direct_route
            else []
        ),
    }
    print(
        "[MOTION READY] Live pose and both raw collision sources are fresh. "
        + (
            "The first costmap-free raw route is being qualified before motion."
            if direct_route
            else "Reviewed-route tracking begins on this control cycle."
        ),
        flush=True,
    )
    odom_reacquire = OdomReacquireState()
    last_known_pose = initial_pose
    last_known_pose_ages = dict(initial_pose_ages)

    def revoke_raw_prefix_commitment(reason: str, now_s: float) -> None:
        nonlocal active_raw_path, committed_raw_prefix
        raw_prefix_continuation.reset()
        commitment = committed_raw_prefix
        if commitment is None:
            return
        event = {
            "elapsed_s": max(0.0, float(now_s) - started),
            "event": "revoked",
            "reason": str(reason),
            "status": commitment.status,
            "candidate_name": commitment.selected_candidate_name,
            "snapshot_identity": commitment.snapshot_identity,
        }
        trace.setdefault("raw_prefix_commitments", []).append(event)
        # Retain the legacy middle-gap evidence channel for old trace readers.
        if commitment.commits_middle_gap:
            trace.setdefault("middle_gap_commitments", []).append(dict(event))
        if active_raw_path is commitment:
            active_raw_path = None
        committed_raw_prefix = None

    def send_zero(label: str) -> None:
        nonlocal command_count, previous
        base.walk_safety._rpc_code(
            client.SetVelocity(0.0, 0.0, 0.0, WATCHDOG_SECONDS), label
        )
        command_count += 1
        previous = (0.0, 0.0, 0.0)
        # A successfully acknowledged HOLD zero is the last physical command.
        # Keep the active-translation watchdog aligned with that command;
        # otherwise it retains the preceding nonzero track request and counts
        # obstacle-wait wall time as active translation, falsely aborting a
        # safe HOLD as a stall after STALL_WINDOW_SECONDS.
        progress_watchdog.mark_sent("hold_zero", 0.0)

    try:
        while monotonic() < deadline:
            if stop_request is not None:
                stop_request.raise_if_requested()
            source.poll(0.0)
            if stop_request is not None:
                stop_request.raise_if_requested()
            now = monotonic()
            try:
                pose, ages = source.current_map_pose(now)
            except OdomAvailabilityRecheck as error:
                raw_planning_control_epoch += 1
                diagnostics = dict(error.diagnostics)
                odom_reacquire.enter(now, diagnostics, reset_window=True)
                revoke_raw_prefix_commitment("odometry unavailable", now)
                active_recovery_decision = None
                active_recovery_key = None
                active_recovery_map_path = None
                stopped_raw_handoff_pending = False
                stopped_raw_handoff_source_stamps = None
                stopped_raw_handoff_snapshot_identity = None
                active_raw_path = None
                raw_final_yaw_armed = False
                raw_hold_active = True
                raw_clear_since = None
                previous_mode = "track"
                if raw_path_switch is not None:
                    raw_path_switch.invalidate()
                    raw_path_unqualified = True
                next_raw_path_replan = min(next_raw_path_replan, now)
                send_zero("odometry unavailable; stopped reacquisition hold")
                state_evidence = odom_reacquire.as_dict(now)
                hold_event = {
                    "elapsed_s": now - started,
                    "phase": "ODOM_REACQUIRE",
                    "reason": str(error),
                    **state_evidence,
                    "observation": diagnostics,
                }
                trace.setdefault("odom_reacquire_holds", []).append(hold_event)
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": "ODOM_REACQUIRE",
                        "stop_reason": str(error),
                        "map_pose": {
                            "x": last_known_pose[0],
                            "y": last_known_pose[1],
                            "yaw": last_known_pose[2],
                        },
                        **last_known_pose_ages,
                        "odom_reacquire": state_evidence,
                        "odom_lapse_observation": diagnostics,
                    }
                )
                hard_reason = odom_reacquire.abort_reason(now)
                if hard_reason is not None:
                    raise SafetyAbort(hard_reason)
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue

            last_known_pose = pose
            last_known_pose_ages = dict(ages)
            if odom_reacquire.active:
                raw_planning_control_epoch += 1
                qualified = odom_reacquire.observe_fresh(now, ages)
                state_evidence = odom_reacquire.as_dict(now)
                revoke_raw_prefix_commitment(
                    "odometry stopped-window reacquisition", now
                )
                # A fresh window completed on this cycle is successful
                # recovery even if the stopped-hold deadline also crossed on
                # this cycle.  Unqualified cycles still fail closed normally.
                hard_reason = (
                    None if qualified else odom_reacquire.abort_reason(now)
                )
                active_recovery_decision = None
                active_recovery_key = None
                active_recovery_map_path = None
                stopped_raw_handoff_pending = False
                stopped_raw_handoff_source_stamps = None
                stopped_raw_handoff_snapshot_identity = None
                active_raw_path = None
                raw_final_yaw_armed = False
                raw_hold_active = True
                raw_clear_since = None
                previous_mode = "track"
                if raw_path_switch is not None:
                    raw_path_switch.invalidate()
                    raw_path_unqualified = True
                next_raw_path_replan = min(next_raw_path_replan, now)
                send_zero(
                    "odometry stable-window qualification hold"
                    if not qualified
                    else "odometry reacquired; zero switch before route rebuild"
                )
                phase = (
                    "ODOM_REACQUIRE"
                    if not qualified
                    else "ODOM_REACQUIRE_QUALIFIED_ZERO"
                )
                hold_event = {
                    "elapsed_s": now - started,
                    "phase": phase,
                    "reason": (
                        "collecting four advancing fresh odometry samples"
                        if not qualified
                        else "stable odometry reacquired; zero switch acknowledged"
                    ),
                    **state_evidence,
                    "observation": dict(ages),
                }
                trace.setdefault("odom_reacquire_holds", []).append(hold_event)
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": phase,
                        "stop_reason": hold_event["reason"],
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        **ages,
                        "odom_reacquire": state_evidence,
                    }
                )
                if hard_reason is not None:
                    raise SafetyAbort(hard_reason)
                if qualified:
                    trace.setdefault("odom_reacquisitions", []).append(
                        {
                            "elapsed_s": now - started,
                            **state_evidence,
                            "zero_switch_cycle": True,
                            "route_rebuild_required": bool(direct_route),
                        }
                    )
                    odom_reacquire.clear()
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue
            if direct_route and active_recovery_planner is not None:
                observe_execution = getattr(
                    active_recovery_planner, "observe_execution_context", None
                )
                if callable(observe_execution):
                    context_reset = observe_execution(
                        current_pose_map=pose,
                        observation_time_s=now,
                        route_identity=direct_route_identity,
                    )
                    if context_reset is not None:
                        # Adjacent qualified odometry, not distance since an
                        # accepted advisory plan, owns continuity. A genuine
                        # discontinuity still revokes all moving authority.
                        raw_planning_control_epoch += 1
                        revoke_raw_prefix_commitment(context_reset, now)
                        send_zero("recovery execution context discontinuity")
                        trace.setdefault("recovery_execution_context_resets", []).append(
                            {"elapsed_s": now - started, "reason": context_reset}
                        )
                        raise SafetyAbort(
                            f"recovery execution context invalid: {context_reset}"
                        )
            if now >= next_fsm_check:
                fsm_id, fsm_mode = base.require_running_fsm(client)
                trace.setdefault("fsm_samples", []).append(
                    {
                        "elapsed_s": now - started,
                        "fsm_id": fsm_id,
                        "fsm_mode": fsm_mode,
                    }
                )
                next_fsm_check = now + FSM_CHECK_PERIOD_SECONDS

            try:
                collision_snapshot = _compat_collision_snapshot(source, now)
            except CollisionGuardRecheck as error:
                raw_planning_control_epoch += 1
                availability_lapse = isinstance(
                    error, CollisionGuardAvailabilityRecheck
                )
                if not availability_lapse:
                    revoke_raw_prefix_commitment(
                        "raw collision data acquisition veto", now
                    )
                active_recovery_decision = None
                active_recovery_key = None
                active_recovery_map_path = None
                stopped_raw_handoff_pending = False
                stopped_raw_handoff_source_stamps = None
                stopped_raw_handoff_snapshot_identity = None
                if raw_path_switch is not None and not availability_lapse:
                    raw_path_switch.invalidate()
                    raw_path_unqualified = True
                    raw_final_yaw_armed = False
                elif raw_path_switch is not None:
                    # Retain the last installed map path while output stays
                    # zero.  It cannot resume until fresh data pass the normal
                    # continuous clear hold and every command is guarded again.
                    raw_path_unqualified = active_raw_path is None
                raw_hold_active = True
                raw_clear_since = None
                previous_mode = "track"
                send_zero("raw collision data acquisition hold")
                hold_event = {
                    "elapsed_s": now - started,
                    **getattr(source, "last_collision_guard", {}),
                }
                trace.setdefault("raw_guard_holds", []).append(hold_event)
                if isinstance(error, CollisionGuardAvailabilityRecheck):
                    trace.setdefault("raw_availability_holds", []).append(
                        dict(hold_event)
                    )
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": "RAW_DATA_REACQUIRE",
                        "stop_reason": str(error),
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue

            path_switch_zero_this_cycle = False
            recovery_lease_expired_this_cycle = False
            if direct_route and raw_final_yaw_armed:
                final_yaw_position_limit = (
                    FINAL_YAW_POSITION_EXIT_M
                    if previous_mode in ("final_yaw", "arrived")
                    else GOAL_POSITION_TOLERANCE_M
                )
                if math.hypot(
                    goal_pose[0] - pose[0], goal_pose[1] - pose[1]
                ) > final_yaw_position_limit:
                    revoke_raw_prefix_commitment(
                        "terminal yaw route position changed", now
                    )
                    assert raw_path_switch is not None
                    raw_path_switch.invalidate()
                    raw_path_unqualified = True
                    raw_final_yaw_armed = False
                    next_raw_path_replan = min(next_raw_path_replan, now)
            terminal_prefix_preserved = bool(
                direct_route
                and active_raw_path is not None
                and active_raw_path.endpoint_is_terminal
                and (
                    math.hypot(*_goal_in_base_frame(pose, goal_pose)) <= 1.0e-6
                    or raw_final_yaw_armed
                )
            )
            if direct_route and raw_planning_worker is not None:
                assert raw_path_switch is not None
                current_planning_signature = _raw_planning_state_signature(
                    active_path=active_raw_path,
                    committed_path=committed_raw_prefix,
                    active_recovery_key=active_recovery_key,
                    stopped_handoff_pending=stopped_raw_handoff_pending,
                    raw_final_yaw_armed=raw_final_yaw_armed,
                    raw_path_unqualified=raw_path_unqualified,
                    switch_state=raw_path_switch,
                )
                try:
                    completed_plan = raw_planning_worker.take_ready()
                except Exception as error:
                    send_zero("asynchronous raw planner failure")
                    raise SafetyAbort(
                        "asynchronous raw planner failed: "
                        f"{type(error).__name__}: {error}"
                    ) from error
                if completed_plan is not None:
                    async_raw_plan_revalidation = None
                    rejection_reason = _async_raw_plan_rejection_reason(
                        completed_plan,
                        now_s=now,
                        current_pose_map=pose,
                        current_previous_command=previous,
                        current_previous_mode=previous_mode,
                        control_epoch=raw_planning_control_epoch,
                        state_signature=current_planning_signature,
                    )
                    if rejection_reason is None:
                        merge_execution = getattr(
                            completed_plan.recovery_planner,
                            "merge_execution_context_from",
                            None,
                        )
                        if callable(merge_execution) and not merge_execution(
                            active_recovery_planner
                        ):
                            rejection_reason = (
                                "recovery execution authority changed while planning"
                            )
                    if rejection_reason is None:
                        (
                            revalidation_clear,
                            revalidation_reason,
                            async_raw_plan_revalidation,
                        ) = _revalidate_async_raw_plan_geometry(
                            completed_plan,
                            now_s=now,
                            current_pose_map=pose,
                            current_snapshot=collision_snapshot,
                            current_previous_command=previous,
                            current_previous_mode=previous_mode,
                            goal_pose=goal_pose,
                            require_exact_stamps=isinstance(
                                source, NavigationSource
                            ),
                            geometry_cache=raw_prefix_continuation.geometry_cache,
                        )
                        if not revalidation_clear:
                            rejection_reason = (
                                "current raw geometry revalidation refused the "
                                f"advisory: {revalidation_reason}"
                            )
                    completion_record = {
                        "sequence": completed_plan.request.sequence,
                        "elapsed_s": now - started,
                        "elapsed_time_basis": "application",
                        "planning_observation_elapsed_s": (
                            completed_plan.request.observation_time_s - started
                        ),
                        "application_map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        "snapshot_identity": completed_plan.request.snapshot.identity,
                        "snapshot_age_s": max(
                            0.0,
                            now - completed_plan.request.snapshot.acquired_at_s,
                        ),
                        "raw_planning_duration_s": (
                            completed_plan.raw_planning_duration_s
                        ),
                        "total_planning_duration_s": (
                            completed_plan.total_planning_duration_s
                        ),
                        "outcome": (
                            "ready_for_application"
                            if rejection_reason is None
                            else "discarded"
                        ),
                        "discard_reason": rejection_reason,
                        "current_geometry_revalidation": (
                            async_raw_plan_revalidation
                        ),
                    }
                    (
                        last_shadow_observation_identity,
                        latest_shadow_tracks,
                        latest_shadow_observation_sequence,
                    ) = _record_shadow_obstacle_observation(
                        tracker=obstacle_track_shadow,
                        snapshot=completed_plan.request.snapshot,
                        clusters=_async_shadow_observation_clusters(
                            completed_plan
                        ),
                        pose_map=completed_plan.request.pose_map,
                        observation_time_s=(
                            completed_plan.request.observation_time_s
                        ),
                        processed_time_s=now,
                        started_time_s=started,
                        trace=trace,
                        planning_sequence=completed_plan.request.sequence,
                        planning_result_outcome=(
                            "ready_for_application"
                            if rejection_reason is None
                            else "discarded"
                        ),
                        discard_reason=rejection_reason,
                        last_observation_identity=(
                            last_shadow_observation_identity
                        ),
                        seen_observation_identities=(
                            seen_shadow_observation_identities
                        ),
                        latest_tracks=latest_shadow_tracks,
                        required_metadata=isinstance(source, NavigationSource),
                        observation_valid=(
                            completed_plan.raw_result.evidence.get(
                                "classification"
                            )
                            != "UNKNOWN_INPUT"
                        ),
                    )
                    trace.setdefault("async_raw_planning", []).append(
                        completion_record
                    )
                    if rejection_reason is None:
                        async_raw_plan_result = completed_plan
                    else:
                        next_raw_path_replan = min(next_raw_path_replan, now)
                if (
                    async_raw_plan_result is None
                    and not raw_planning_worker.pending
                    and now >= next_raw_path_replan
                    and not terminal_prefix_preserved
                ):
                    assert stable_raw_planner is not None
                    assert active_recovery_planner is not None
                    goal_base_xy = _goal_in_base_frame(pose, goal_pose)
                    recovery_command_context = bool(
                        active_recovery_decision is not None
                        and active_recovery_decision.selected is not None
                    )
                    nonholonomic_recovery_state = bool(
                        recovery_command_context
                        or abs(previous[1]) > 1.0e-12
                        or str(previous_mode).startswith("active_")
                    )
                    stopped_start_probe = bool(
                        stopped_raw_handoff_pending
                        or nonholonomic_recovery_state
                    )
                    planner_previous_command = (
                        (0.0, 0.0, 0.0) if stopped_start_probe else previous
                    )
                    planner_previous_mode = (
                        "rotate" if stopped_start_probe else previous_mode
                    )
                    recovery_lease_check = getattr(
                        active_recovery_planner, "lease_active", None
                    )
                    recovery_lease_active = bool(
                        callable(recovery_lease_check)
                        and recovery_lease_check(now)
                    )
                    startup_sweep_pending = not _startup_observation_sweep_complete(
                        active_recovery_planner
                    )
                    raw_planning_sequence += 1
                    frozen_planning_snapshot = (
                        _freeze_collision_snapshot_for_planning(collision_snapshot)
                    )
                    request = AsyncRawPlanningRequest(
                        sequence=raw_planning_sequence,
                        control_epoch=raw_planning_control_epoch,
                        submitted_at_s=monotonic(),
                        observation_time_s=now,
                        snapshot=frozen_planning_snapshot,
                        pose_map=tuple(float(value) for value in pose),
                        goal_base_xy=goal_base_xy,
                        previous_command=tuple(float(value) for value in previous),
                        previous_mode=str(previous_mode),
                        planner_previous_command=tuple(
                            float(value) for value in planner_previous_command
                        ),
                        planner_previous_mode=str(planner_previous_mode),
                        stopped_start_probe=stopped_start_probe,
                        recovery_command_context=recovery_command_context,
                        recovery_lease_active=recovery_lease_active,
                        startup_sweep_pending=startup_sweep_pending,
                        committed_prefix_status=(
                            None
                            if committed_raw_prefix is None
                            else committed_raw_prefix.status
                        ),
                        state_signature=current_planning_signature,
                        route_identity=str(direct_route_identity),
                    )
                    submission_started = time.perf_counter()
                    raw_planning_worker.submit(
                        request, stable_raw_planner, active_recovery_planner
                    )
                    submission_duration_s = time.perf_counter() - submission_started
                    trace.setdefault("async_raw_planning", []).append(
                        {
                            "sequence": request.sequence,
                            "elapsed_s": now - started,
                            "elapsed_time_basis": "planning_observation",
                            "snapshot_identity": request.snapshot.identity,
                            "outcome": "submitted",
                            "submission_copy_duration_s": submission_duration_s,
                        }
                    )
                    next_raw_path_replan = now + RAW_PATH_REPLAN_PERIOD_SECONDS
            raw_plan_cycle_ready = bool(
                direct_route
                and (
                    (
                        raw_planning_worker is None
                        and now >= next_raw_path_replan
                    )
                    or async_raw_plan_result is not None
                    or (
                        raw_planning_worker is not None
                        and terminal_prefix_preserved
                        and now >= next_raw_path_replan
                    )
                )
            )
            if raw_plan_cycle_ready:
                assert raw_path_switch is not None
                async_control_context = None
                async_application_sequence = (
                    None
                    if async_raw_plan_result is None
                    else async_raw_plan_result.request.sequence
                )
                goal_base_xy = _goal_in_base_frame(pose, goal_pose)
                if (
                    active_raw_path is not None
                    and active_raw_path.endpoint_is_terminal
                    and (
                        math.hypot(*goal_base_xy) <= 1.0e-6
                        or raw_final_yaw_armed
                    )
                ):
                    # Preserve the already checked terminal prefix at the
                    # exact XY goal; a duplicate zero-length prefix is not a
                    # valid input to the tracker. Final yaw remains guarded.
                    raw_path_unqualified = False
                    raw_path_switch.active_key = (
                        active_raw_path.status,
                        active_raw_path.selected_side,
                        active_raw_path.selected_candidate_name,
                        True,
                    )
                else:
                    assert stable_raw_planner is not None
                    if async_raw_plan_result is not None:
                        async_request = async_raw_plan_result.request
                        async_control_context = (
                            now,
                            pose,
                            collision_snapshot,
                            previous,
                            previous_mode,
                        )
                        now = async_request.observation_time_s
                        pose = async_request.pose_map
                        collision_snapshot = async_request.snapshot
                        previous = async_request.previous_command
                        previous_mode = async_request.previous_mode
                        goal_base_xy = async_request.goal_base_xy
                        stable_raw_planner = async_raw_plan_result.stable_planner
                        raw_result = async_raw_plan_result.raw_result
                        planning_started = time.perf_counter()
                        planning_duration_s = (
                            async_raw_plan_result.raw_planning_duration_s
                        )
                    else:
                        planning_started = time.perf_counter()
                    recovery_command_context = bool(
                        active_recovery_decision is not None
                        and active_recovery_decision.selected is not None
                    )
                    nonholonomic_recovery_state = bool(
                        recovery_command_context
                        or abs(previous[1]) > 1.0e-12
                        or str(previous_mode).startswith("active_")
                    )
                    stopped_start_probe = bool(
                        stopped_raw_handoff_pending
                        or nonholonomic_recovery_state
                    )
                    planner_previous_command = (
                        (0.0, 0.0, 0.0)
                        if stopped_start_probe
                        else previous
                    )
                    planner_previous_mode = (
                        "rotate" if stopped_start_probe else previous_mode
                    )
                    if async_raw_plan_result is None:
                        raw_result = stable_raw_planner.plan(
                            collision_snapshot.points_by_source,
                            goal_base_xy,
                            current_pose_map=pose,
                            observation_time_s=now,
                            observation_identity=collision_snapshot.identity,
                            footprint=G1_COLLISION_FOOTPRINT,
                            stop_model=G1_COLLISION_STOP_MODEL,
                            self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
                            planner_config=G1_RAW_CLOUD_DETOUR_CONFIG,
                            initial_previous_command=planner_previous_command,
                            initial_previous_mode=planner_previous_mode,
                            fixed_route_corridor=None,
                        )
                        planning_duration_s = time.perf_counter() - planning_started
                    source_stamp_token = _collision_source_stamp_token(
                        collision_snapshot,
                        required=isinstance(source, NavigationSource),
                    )
                    route_entry_requires_bounded_reorientation = (
                        async_raw_plan_result.route_entry_requires_bounded_reorientation
                        if async_raw_plan_result is not None
                        else _raw_route_entry_requires_bounded_reorientation(
                            raw_result,
                            goal_base_xy,
                            previous_command=planner_previous_command,
                            previous_mode=planner_previous_mode,
                        )
                    )
                    assert active_recovery_planner is not None
                    startup_sweep_pending_before_plan = (
                        async_raw_plan_result.request.startup_sweep_pending
                        if async_raw_plan_result is not None
                        else not _startup_observation_sweep_complete(
                            active_recovery_planner
                        )
                    )
                    startup_sweep_complete_after_plan = not (
                        startup_sweep_pending_before_plan
                    )
                    planner_input_valid = (
                        raw_result.evidence.get("classification") != "UNKNOWN_INPUT"
                    )
                    shadow_track_error: dict[str, str] | None = None
                    if (
                        async_raw_plan_result is None
                        and obstacle_track_shadow is not None
                    ):
                        current_clusters = tuple(
                            getattr(
                                stable_raw_planner,
                                "last_current_snapshot_clusters",
                                raw_result.clusters,
                            )
                        )
                        (
                            last_shadow_observation_identity,
                            latest_shadow_tracks,
                            latest_shadow_observation_sequence,
                        ) = _record_shadow_obstacle_observation(
                            tracker=obstacle_track_shadow,
                            snapshot=collision_snapshot,
                            clusters=current_clusters,
                            pose_map=pose,
                            observation_time_s=now,
                            processed_time_s=now,
                            started_time_s=started,
                            trace=trace,
                            planning_sequence=None,
                            planning_result_outcome="synchronous_application",
                            discard_reason=None,
                            last_observation_identity=(
                                last_shadow_observation_identity
                            ),
                            seen_observation_identities=(
                                seen_shadow_observation_identities
                            ),
                            latest_tracks=latest_shadow_tracks,
                            required_metadata=isinstance(
                                source, NavigationSource
                            ),
                            observation_valid=planner_input_valid,
                        )
                    shadow_tracks = latest_shadow_tracks
                    continuation_path: ActiveRawPath | None = None
                    continuation_evidence: dict[str, Any] | None = None
                    if (
                        committed_raw_prefix is not None
                        and not committed_raw_prefix.endpoint_is_terminal
                        and not startup_sweep_pending_before_plan
                        and active_recovery_decision is None
                        and not stopped_raw_handoff_pending
                        and not raw_hold_active
                        and planner_input_valid
                    ):
                        (
                            continuation_now, continuation_pose,
                            continuation_snapshot, continuation_previous,
                            continuation_mode,
                        ) = async_control_context or (
                            now, pose, collision_snapshot, previous, previous_mode
                        )
                        continuation_path, continuation_evidence = (
                            raw_prefix_continuation.observe(
                                active=committed_raw_prefix,
                                candidate_result=raw_result,
                                candidate_pose=pose,
                                current_pose=continuation_pose,
                                goal_pose=goal_pose,
                                previous_command=continuation_previous,
                                previous_mode=continuation_mode,
                                current_snapshot=continuation_snapshot,
                                now_s=continuation_now,
                                require_exact_stamps=isinstance(source, NavigationSource),
                            )
                        )
                        if continuation_evidence.get("progress_fraction", 0.0) >= 0.75:
                            trace.setdefault("raw_prefix_continuations", []).append({
                                "elapsed_s": continuation_now - started,
                                **continuation_evidence,
                            })
                    continuous_prefix_switch = continuation_path is not None
                    detour_upgrade_pending = bool(
                        committed_raw_prefix is not None
                        and committed_raw_prefix.status == RAW_PATH_CLEAR_DIRECT
                        and raw_result.status == RAW_PATH_DETOUR
                    )
                    raw_prefix_commitment_retained = bool(
                        committed_raw_prefix is not None
                        and planner_input_valid
                        and not detour_upgrade_pending
                        and not startup_sweep_pending_before_plan
                        and not continuous_prefix_switch
                    )
                    if committed_raw_prefix is not None and not planner_input_valid:
                        revoke_raw_prefix_commitment(
                            "raw route planner input contract became invalid", now
                        )
                    if continuous_prefix_switch:
                        # Two advancing raw-source observations certified the
                        # frozen successor using the actual moving command.
                        # Keep the velocity history and command guard active.
                        install_path, hold_zero, material_switch = True, False, False
                        route_entry_requires_bounded_reorientation = False
                        raw_path_switch.active_key = RawPathSwitchState.key(raw_result)
                        raw_path_switch.cancel_pending()
                    elif (
                        startup_sweep_pending_before_plan
                        or (
                            route_entry_requires_bounded_reorientation
                            and committed_raw_prefix is None
                        )
                    ):
                        # Do not let an initially clear long-horizon result
                        # bypass the bounded left/right observation sweep.  We
                        # intentionally do not choose a turn here: the active
                        # planner tests every scan primitive against this exact
                        # raw snapshot and can return BLOCKED.  Long-route
                        # qualification restarts from fresh observations after
                        # the sweep completes.
                        raw_path_switch.invalidate()
                        install_path = False
                        hold_zero = False
                        material_switch = False
                    elif raw_prefix_commitment_retained:
                        # The map-fixed prefix was already rollout-certified
                        # from a stopped, two-snapshot-qualified start.  Keep it
                        # through ordinary long-horizon class flicker.  This
                        # does not authorize a command: the exact current and
                        # previous swept volumes are still checked below just
                        # before every RPC.
                        install_path = False
                        hold_zero = False
                        material_switch = False
                        raw_path_switch.cancel_pending()
                    else:
                        install_path, hold_zero, material_switch = (
                            raw_path_switch.observe(
                                raw_result,
                                now,
                                source_stamps=source_stamp_token,
                            )
                        )
                    was_stopped_raw_handoff_pending = stopped_raw_handoff_pending
                    post_zero_observation_advanced = False
                    if (
                        was_stopped_raw_handoff_pending
                        and not raw_prefix_commitment_retained
                    ):
                        post_zero_observation_advanced = (
                            _source_observation_advanced_after_handoff(
                                source_stamp_token,
                                stopped_raw_handoff_source_stamps,
                                current_identity=collision_snapshot.identity,
                                handoff_identity=(
                                    stopped_raw_handoff_snapshot_identity
                                ),
                                require_exact_stamps=isinstance(
                                    source, NavigationSource
                                ),
                            )
                        )
                        if not post_zero_observation_advanced:
                            # The zero RPC was acknowledged, but this is still
                            # the pre-zero physical sensor observation.  It
                            # cannot certify the first post-handoff command.
                            install_path = False
                            hold_zero = True
                            material_switch = False
                        elif raw_result.status == RAW_PATH_BLOCKED:
                            # Fresh post-zero geometry remains blocked.  The
                            # stopped controller may now select a new exact
                            # full-planar recovery primitive.
                            stopped_raw_handoff_pending = False
                            stopped_raw_handoff_source_stamps = None
                            stopped_raw_handoff_snapshot_identity = None
                        elif install_path:
                            # A fresh stopped-start CLEAR/DETOUR result may now
                            # become route authority.
                            stopped_raw_handoff_pending = False
                            stopped_raw_handoff_source_stamps = None
                            stopped_raw_handoff_snapshot_identity = None
                        else:
                            # A changed route class still owes its ordinary
                            # two-observation qualification while stopped.
                            install_path = False
                            hold_zero = True
                            material_switch = False

                    handoff_started = bool(
                        not raw_prefix_commitment_retained
                        and not was_stopped_raw_handoff_pending
                        and nonholonomic_recovery_state
                        and raw_result.status
                        in (RAW_PATH_CLEAR_DIRECT, RAW_PATH_DETOUR)
                        and install_path
                    )
                    if handoff_started:
                        # Never install a forward/yaw rollout whose probe was
                        # computed while a lateral/full-planar command was the
                        # last physical request.  Convert the already-required
                        # material switch into a guarded zero and replan from a
                        # newer observation on the next cycle.
                        stopped_raw_handoff_pending = True
                        stopped_raw_handoff_source_stamps = source_stamp_token
                        stopped_raw_handoff_snapshot_identity = (
                            collision_snapshot.identity
                        )
                        install_path = False
                        hold_zero = True
                        material_switch = True
                    recovery_map_path: tuple[tuple[float, float], ...] | None = None
                    recovery_path_changed = False
                    recovery_lease_check = getattr(
                        active_recovery_planner, "lease_active", None
                    )
                    recovery_lease_active = (
                        async_raw_plan_result.request.recovery_lease_active
                        if async_raw_plan_result is not None
                        else bool(
                            callable(recovery_lease_check)
                            and recovery_lease_check(now)
                        )
                    )
                    handoff_waiting = bool(
                        not raw_prefix_commitment_retained
                        and (
                            handoff_started
                            or (
                                was_stopped_raw_handoff_pending
                                and stopped_raw_handoff_pending
                            )
                        )
                    )
                    if raw_prefix_commitment_retained or continuous_prefix_switch:
                        assert committed_raw_prefix is not None
                        assert active_recovery_planner is not None
                        retire_recovery = getattr(
                            active_recovery_planner,
                            "retire_active_primitive",
                            None,
                        )
                        if callable(retire_recovery):
                            retire_recovery(
                                current_pose_map=pose,
                                observation_time_s=now,
                                route_identity=direct_route_identity,
                            )
                        else:
                            active_recovery_planner.reset()
                        active_recovery_decision = None
                        active_recovery_key = None
                        active_recovery_map_path = None
                    elif handoff_waiting:
                        assert active_recovery_planner is not None
                        retire_recovery = getattr(
                            active_recovery_planner,
                            "retire_active_primitive",
                            None,
                        )
                        if handoff_started:
                            if callable(retire_recovery):
                                retire_recovery(
                                    current_pose_map=pose,
                                    observation_time_s=now,
                                    route_identity=direct_route_identity,
                                )
                            else:
                                active_recovery_planner.reset()
                        active_recovery_decision = None
                        active_recovery_key = None
                        active_recovery_map_path = None
                    elif (
                        startup_sweep_pending_before_plan
                        or route_entry_requires_bounded_reorientation
                        or raw_result.status == RAW_PATH_BLOCKED
                        or recovery_lease_active
                        or recovery_command_context
                    ):
                        assert active_recovery_planner is not None
                        if async_raw_plan_result is not None:
                            if async_raw_plan_result.recovery_error is not None:
                                error = async_raw_plan_result.recovery_error
                                raise SafetyAbort(
                                    "asynchronous active recovery planner failed: "
                                    f"{type(error).__name__}: {error}"
                                ) from error
                            recovery_decision = (
                                async_raw_plan_result.recovery_decision
                            )
                            if recovery_decision is None:
                                raise SafetyAbort(
                                    "asynchronous planner omitted a required "
                                    "active recovery decision"
                                )
                            active_recovery_planner = (
                                async_raw_plan_result.recovery_planner
                            )
                            startup_sweep_complete_after_plan = (
                                async_raw_plan_result.startup_sweep_complete_after_plan
                            )
                        else:
                            nominal_recovery_result = (
                                raw_result
                                if route_entry_requires_bounded_reorientation
                                else (
                                    _active_recovery_probe_result(raw_result)
                                    if stopped_start_probe
                                    else raw_result
                                )
                            )
                            recovery_decision = active_recovery_planner.plan(
                                collision_snapshot.points_by_source,
                                goal_base_xy,
                                current_pose_map=pose,
                                observation_time_s=now,
                                observation_identity=collision_snapshot.identity,
                                route_identity=direct_route_identity,
                                nominal_result=nominal_recovery_result,
                                footprint=G1_COLLISION_FOOTPRINT,
                                stop_model=G1_COLLISION_STOP_MODEL,
                                self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
                                raw_detour_config=G1_RAW_CLOUD_DETOUR_CONFIG,
                                previous_command=previous,
                                preferred_side=(
                                    raw_result.selected_side
                                    if route_entry_requires_bounded_reorientation
                                    and raw_result.status == RAW_PATH_DETOUR
                                    and raw_result.selected_side
                                    in ("LEFT", "RIGHT")
                                    else None
                                ),
                                fixed_route_corridor=None,
                            )
                            startup_sweep_complete_after_plan = (
                                _startup_observation_sweep_complete(
                                    active_recovery_planner
                                )
                            )
                        prior_selected_recovery = (
                            None
                            if active_recovery_decision is None
                            else active_recovery_decision.selected
                        )
                        active_recovery_decision = recovery_decision
                        selected_recovery = recovery_decision.selected
                        if selected_recovery is None:
                            active_recovery_key = None
                            active_recovery_map_path = None
                            if startup_sweep_pending_before_plan:
                                # A scan endpoint may complete into a genuinely
                                # blocked normal decision.  Never fall through
                                # to the unqualified reviewed straight line;
                                # stop and let the next fresh raw observation
                                # qualify either recovery or the long route.
                                install_path = False
                                hold_zero = True
                                material_switch = False
                                raw_final_yaw_armed = False
                        else:
                            next_recovery_key = selected_recovery.name
                            recovery_changed = next_recovery_key != active_recovery_key
                            recovery_transition_zero = bool(
                                recovery_changed
                                and recovery_transition_requires_zero(
                                    prior_selected_recovery,
                                    selected_recovery,
                                )
                            )
                            active_recovery_key = next_recovery_key
                            install_path = False
                            # A semantic route-name change is not itself a
                            # reason to stop.  Compatible commands blend under
                            # the acceleration limiter because this candidate
                            # already included the previous command's complete
                            # stopping sweep and the 20 Hz guard checks both
                            # again immediately before the RPC.  True motion
                            # reversals still receive one explicit zero cycle.
                            hold_zero = recovery_transition_zero
                            material_switch = recovery_transition_zero
                            raw_final_yaw_armed = False
                            if recovery_changed or active_recovery_map_path is None:
                                active_recovery_map_path = _recovery_path_to_map(
                                    pose, selected_recovery
                                )
                                recovery_path_changed = True
                            recovery_map_path = active_recovery_map_path
                            if recovery_changed:
                                trace.setdefault(
                                    "active_recovery_handoffs", []
                                ).append(
                                    {
                                        "elapsed_s": now - started,
                                        "from": (
                                            None
                                            if prior_selected_recovery is None
                                            else prior_selected_recovery.name
                                        ),
                                        "to": selected_recovery.name,
                                        "stopped_cycle_required": (
                                            recovery_transition_zero
                                        ),
                                        "continuous_blend": (
                                            not recovery_transition_zero
                                        ),
                                        "snapshot_identity": (
                                            collision_snapshot.identity
                                        ),
                                    }
                                )
                        trace.setdefault("active_recovery_decisions", []).append(
                            {
                                "elapsed_s": now - started,
                                "snapshot_identity": collision_snapshot.identity,
                                **recovery_decision.as_dict(),
                            }
                        )
                    else:
                        assert active_recovery_planner is not None
                        retire_recovery = getattr(
                            active_recovery_planner,
                            "retire_active_primitive",
                            None,
                        )
                        if callable(retire_recovery):
                            retire_recovery(
                                current_pose_map=pose,
                                observation_time_s=now,
                                route_identity=direct_route_identity,
                            )
                        else:
                            # Compatibility for offline test doubles.  The
                            # production planner preserves map-corridor and
                            # loop-anchor state across a CLEAR/DETOUR frame.
                            active_recovery_planner.reset()
                        active_recovery_decision = None
                        active_recovery_key = None
                        active_recovery_map_path = None
                    planning_duration_s = (
                        async_raw_plan_result.total_planning_duration_s
                        if async_raw_plan_result is not None
                        else time.perf_counter() - planning_started
                    )
                    plan_geometry_revalidated = bool(
                        async_raw_plan_result is not None
                        and async_raw_plan_revalidation is not None
                        and async_raw_plan_revalidation.get("outcome") == "CLEAR"
                    )
                    plan_snapshot_age_s = (
                        float(
                            async_raw_plan_revalidation[
                                "current_snapshot_age_s"
                            ]
                        )
                        if plan_geometry_revalidated
                        else max(
                            planning_duration_s,
                            monotonic() - collision_snapshot.acquired_at_s,
                        )
                    )
                    if (
                        not plan_geometry_revalidated
                        and
                        plan_snapshot_age_s
                        > RAW_ROUTE_PLAN_MAX_SNAPSHOT_AGE_SECONDS
                    ):
                        # A slow advisory replan cannot invalidate the
                        # already certified map-fixed prefix.  This cycle is
                        # still a mandatory zero because its frozen snapshot
                        # is too old for a command; the prefix may resume only
                        # after a fresh exact-time command guard succeeds.
                        raw_final_yaw_armed = False
                        install_path = False
                        hold_zero = True
                        material_switch = False
                        active_recovery_decision = None
                        active_recovery_key = None
                        active_recovery_map_path = None
                        if not raw_prefix_commitment_retained:
                            raw_path_switch.invalidate()
                            stopped_raw_handoff_pending = False
                            stopped_raw_handoff_source_stamps = None
                            stopped_raw_handoff_snapshot_identity = None
                        recovery_map_path = None
                        source.last_collision_guard = {
                            "state": "UNKNOWN",
                            "reason": (
                                "raw route computation outlived its frozen "
                                f"snapshot ({plan_snapshot_age_s:.3f} s)"
                            ),
                            "condition_kind": "TRANSIENT_AVAILABILITY",
                            "recoverable": True,
                            "snapshot_identity": collision_snapshot.identity,
                        }
                    if (
                        install_path
                        and not continuous_prefix_switch
                        and not material_switch
                        and active_raw_path is not None
                        and active_raw_path.status == RAW_PATH_DETOUR
                        and raw_result.status == RAW_PATH_DETOUR
                        and active_raw_path.selected_side == raw_result.selected_side
                        and active_raw_path.endpoint_is_terminal
                        == _raw_result_endpoint_is_terminal(raw_result)
                    ):
                        # Keep a moving detour fixed in map coordinates.  A
                        # current-pose-relative replacement would ratchet the
                        # lateral offset on every 5 Hz refresh and was not the
                        # geometry certified from a stopped start.
                        install_path = False
                    map_path: tuple[tuple[float, float], ...] | None = (
                        committed_raw_prefix.points_map
                        if raw_prefix_commitment_retained
                        and committed_raw_prefix is not None
                        else recovery_map_path
                    )
                    if recovery_map_path is not None and recovery_path_changed:
                        source.path_version += 1
                        publisher = getattr(source, "publish_runtime_path", None)
                        if callable(publisher):
                            publisher(recovery_map_path)
                        assert active_recovery_decision is not None
                        assert active_recovery_decision.selected is not None
                        trace.setdefault("path_updates", []).append(
                            {
                                "elapsed_s": now - started,
                                "version": source.path_version,
                                "point_count": len(recovery_map_path),
                                "provider": "active_local_recovery",
                                "status": active_recovery_decision.state,
                                "selected_side": active_recovery_planner.latched_side,
                                "evidence_digest": (
                                    active_recovery_decision.evidence_digest
                                ),
                                "snapshot_identity": collision_snapshot.identity,
                                "planning_duration_s": (
                                    time.perf_counter() - planning_started
                                ),
                                "endpoint_is_terminal": False,
                                "planned_from": {
                                    "x": pose[0],
                                    "y": pose[1],
                                    "yaw": pose[2],
                                },
                            }
                        )
                    elif recovery_map_path is not None:
                        # The retained primitive was re-certified against this
                        # exact snapshot, but its map-space endpoint is still
                        # the one committed at lease start.  Do not republish a
                        # pose-relative replacement.
                        map_path = recovery_map_path
                    elif install_path:
                        installation_now = continuation_now if continuous_prefix_switch else now
                        installation_pose = continuation_pose if continuous_prefix_switch else pose
                        if committed_raw_prefix is not None:
                            revoke_raw_prefix_commitment(
                                "moving successor qualified after 75% progress"
                                if continuous_prefix_switch else
                                "persistent detour replaced clear raw prefix",
                                installation_now,
                            )
                        map_path = (
                            continuation_path.points_map
                            if continuation_path is not None else
                            _raw_path_to_map(pose, goal_pose, raw_result)
                        )
                        selected_candidate_name = _raw_result_candidate_name(
                            raw_result
                        )
                        selected_middle_gap = _raw_result_middle_gap(raw_result)
                        raw_final_yaw_armed = False
                        active_raw_path = continuation_path or ActiveRawPath(
                            points_map=map_path,
                            endpoint_is_terminal=_raw_result_endpoint_is_terminal(
                                raw_result
                            ),
                            status=raw_result.status,
                            selected_side=raw_result.selected_side,
                            selected_candidate_name=selected_candidate_name,
                            selected_middle_gap=selected_middle_gap,
                            evidence_digest=raw_result.evidence_digest,
                            snapshot_identity=collision_snapshot.identity,
                        )
                        if continuation_path is not None:
                            selected_candidate_name = continuation_path.selected_candidate_name
                            selected_middle_gap = continuation_path.selected_middle_gap
                        if active_raw_path.commits_raw_prefix:
                            committed_raw_prefix = active_raw_path
                            if (
                                active_raw_path.status == RAW_PATH_DETOUR
                                and active_raw_path.selected_side
                                in ("LEFT", "RIGHT")
                            ):
                                # Only a temporally qualified, installed raw
                                # detour may seed recovery.  Anchor that
                                # body-relative label in the map frame now;
                                # one-frame candidate noise has no authority.
                                seed_recovery_side = getattr(
                                    active_recovery_planner,
                                    "seed_preferred_side",
                                    None,
                                )
                                if callable(seed_recovery_side):
                                    seed_recovery_side(
                                        active_raw_path.selected_side,
                                        current_pose_map=pose,
                                        observation_time_s=now,
                                        route_identity=direct_route_identity,
                                    )
                            commitment_event = {
                                "elapsed_s": installation_now - started,
                                "event": "armed",
                                "status": active_raw_path.status,
                                "candidate_name": selected_candidate_name,
                                "snapshot_identity": active_raw_path.snapshot_identity,
                                "moving_handoff": continuous_prefix_switch,
                                "path_point_count": len(map_path),
                                "endpoint_is_terminal": (
                                    active_raw_path.endpoint_is_terminal
                                ),
                                "selected_middle_gap": dict(
                                    selected_middle_gap or {}
                                ),
                            }
                            trace.setdefault(
                                "raw_prefix_commitments", []
                            ).append(commitment_event)
                            # Retain the legacy middle-gap evidence channel for
                            # existing offline trace readers.
                            if active_raw_path.commits_middle_gap:
                                trace.setdefault(
                                    "middle_gap_commitments", []
                                ).append(dict(commitment_event))
                        source.path_points = map_path
                        source.path_planned_from = installation_pose
                        source.path_received_at = installation_now
                        source.path_version += 1
                        publisher = getattr(source, "publish_runtime_path", None)
                        if callable(publisher):
                            publisher(map_path)
                        trace.setdefault("path_updates", []).append(
                            {
                                "elapsed_s": installation_now - started,
                                "version": source.path_version,
                                "point_count": len(map_path),
                                "provider": "raw_cloud_receding_path",
                                "status": raw_result.status,
                                "selected_side": raw_result.selected_side,
                                "selected_candidate_name": (
                                    selected_candidate_name
                                ),
                                "evidence_digest": active_raw_path.evidence_digest,
                                "snapshot_identity": active_raw_path.snapshot_identity,
                                "moving_handoff": continuous_prefix_switch,
                                "planning_duration_s": planning_duration_s,
                                "endpoint_is_terminal": (
                                    active_raw_path.endpoint_is_terminal
                                ),
                                "planned_from": {
                                    "x": installation_pose[0],
                                    "y": installation_pose[1],
                                    "yaw": installation_pose[2],
                                },
                            }
                        )
                    raw_path_unqualified = bool(hold_zero and not material_switch)
                    if hold_zero:
                        raw_final_yaw_armed = False
                    path_switch_zero_this_cycle = bool(material_switch)
                    decision_record = _raw_path_trace_record(
                        elapsed_s=now - started,
                        result=raw_result,
                        map_path=map_path,
                        snapshot_metadata={
                            "identity": collision_snapshot.identity,
                            "odom_stamp_ns": collision_snapshot.odom_stamp_ns,
                            "sources": {
                                name: dict(metadata)
                                for name, metadata in collision_snapshot.source_metadata.items()
                            },
                        },
                        installed=install_path,
                        hold_zero=hold_zero,
                        material_switch=material_switch,
                    )
                    decision_record["planning_duration_s"] = planning_duration_s
                    if continuation_evidence is not None:
                        decision_record["moving_prefix_continuation"] = continuation_evidence
                    decision_record["shadow_obstacle_tracks"] = list(
                        shadow_tracks
                    )
                    decision_record["shadow_obstacle_observation_sequence"] = (
                        latest_shadow_observation_sequence
                    )
                    decision_record["shadow_obstacle_observation_pose_map"] = {
                        "x": pose[0],
                        "y": pose[1],
                        "yaw": pose[2],
                    }
                    decision_record["async_planning_sequence"] = (
                        async_application_sequence
                    )
                    decision_record["shadow_obstacle_track_error"] = (
                        shadow_track_error
                    )
                    decision_record["snapshot_age_after_planning_s"] = (
                        plan_snapshot_age_s
                    )
                    decision_record["current_geometry_revalidation"] = (
                        async_raw_plan_revalidation
                    )
                    decision_record["active_recovery_state"] = (
                        active_recovery_decision.state
                        if active_recovery_decision is not None
                        else None
                    )
                    decision_record["raw_prefix_commitment_retained"] = bool(
                        raw_prefix_commitment_retained
                    )
                    decision_record["raw_prefix_commitment_candidate"] = (
                        committed_raw_prefix.selected_candidate_name
                        if committed_raw_prefix is not None
                        else None
                    )
                    decision_record["detour_upgrade_pending"] = bool(
                        detour_upgrade_pending
                    )
                    decision_record[
                        "route_entry_requires_bounded_reorientation"
                    ] = bool(route_entry_requires_bounded_reorientation)
                    decision_record["startup_observation_sweep_pending_before_plan"] = (
                        startup_sweep_pending_before_plan
                    )
                    decision_record["startup_observation_sweep_complete_after_plan"] = (
                        startup_sweep_complete_after_plan
                    )
                    decision_record["middle_gap_commitment_retained"] = bool(
                        raw_prefix_commitment_retained
                        and committed_raw_prefix is not None
                        and committed_raw_prefix.commits_middle_gap
                    )
                    decision_record["middle_gap_commitment_candidate"] = (
                        committed_raw_prefix.selected_candidate_name
                        if committed_raw_prefix is not None
                        and committed_raw_prefix.commits_middle_gap
                        else None
                    )
                    decision_record["planner_start_contract"] = (
                        "prospective_stopped_handoff"
                        if stopped_start_probe
                        else "exact_live_tracker_state"
                    )
                    decision_record["actual_previous_command"] = list(previous)
                    decision_record["actual_previous_mode"] = previous_mode
                    decision_record["stopped_handoff_started"] = handoff_started
                    decision_record["stopped_handoff_pending"] = (
                        stopped_raw_handoff_pending
                    )
                    decision_record["post_zero_observation_advanced"] = (
                        post_zero_observation_advanced
                        if was_stopped_raw_handoff_pending
                        else None
                    )
                    decision_record["elapsed_time_basis"] = (
                        "planning_observation"
                        if async_control_context is not None
                        else "control_current"
                    )
                    decision_record["planning_observation_context"] = {
                        "elapsed_s": now - started,
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        "previous_command": list(previous),
                        "previous_mode": previous_mode,
                    }
                    if async_control_context is not None:
                        (
                            application_now,
                            application_pose,
                            _application_snapshot,
                            application_previous,
                            application_previous_mode,
                        ) = async_control_context
                        decision_record["application_context"] = {
                            "elapsed_s": application_now - started,
                            "map_pose": {
                                "x": application_pose[0],
                                "y": application_pose[1],
                                "yaw": application_pose[2],
                            },
                            "previous_command": list(application_previous),
                            "previous_mode": application_previous_mode,
                        }
                    else:
                        decision_record["application_context"] = dict(
                            decision_record["planning_observation_context"]
                        )
                    trace.setdefault("raw_path_decisions", []).append(decision_record)
                    if (
                        active_recovery_decision is not None
                        and active_recovery_decision.selected is not None
                        and material_switch
                    ):
                        selected = active_recovery_decision.selected
                        print(
                            f"[ACTIVE RECOVERY {active_recovery_decision.state}] "
                            f"{selected.name} command "
                            f"(vx={selected.vx_mps:+.2f}, "
                            f"vy={selected.vy_mps:+.2f}, "
                            f"omega={selected.omega_rad_s:+.2f}); switching "
                            "cycle remains zero, then exact raw guards stay active.",
                            flush=True,
                        )
                    elif handoff_started:
                        side_label = raw_result.selected_side or "DIRECT"
                        print(
                            f"[RAW PATH {raw_result.status}] {side_label}; "
                            "recovery-to-route guarded zero acknowledged. "
                            "Waiting for a newer stopped-start sensor "
                            "observation before installation.",
                            flush=True,
                        )
                    elif material_switch:
                        side_label = raw_result.selected_side or "DIRECT"
                        print(
                            f"[RAW PATH {raw_result.status}] {side_label}; installed "
                            f"live path version {source.path_version} from current "
                            "FAST-LIO pose. This switching cycle remains zero.",
                            flush=True,
                        )
                    elif (
                        raw_result.status == RAW_PATH_BLOCKED
                        and (
                            active_recovery_decision is None
                            or active_recovery_decision.selected is None
                        )
                        and now >= next_raw_block_report
                    ):
                        print(
                            "[ACTIVE RECOVERY BLOCKED] Zero held; no direct, "
                            "detour, rotation, lateral, or reverse swept primitive "
                            f"is clear: {raw_result.reason}",
                            flush=True,
                        )
                        next_raw_block_report = now + 1.0
                next_raw_path_replan = (
                    now
                    if stopped_raw_handoff_pending
                    else now + RAW_PATH_REPLAN_PERIOD_SECONDS
                )
                if async_control_context is not None:
                    (
                        now,
                        pose,
                        collision_snapshot,
                        previous,
                        previous_mode,
                    ) = async_control_context
                if async_application_sequence is not None:
                    trace.setdefault("async_raw_planning", []).append(
                        {
                            "sequence": async_application_sequence,
                            "elapsed_s": now - started,
                            "elapsed_time_basis": "application",
                            "planning_observation_elapsed_s": (
                                async_raw_plan_result.request.observation_time_s
                                - started
                            ),
                            "application_map_pose": {
                                "x": pose[0],
                                "y": pose[1],
                                "yaw": pose[2],
                            },
                            "outcome": (
                                "discarded"
                                if async_control_context is None
                                else "applied"
                            ),
                            "discard_reason": (
                                "terminal prefix entered final-yaw handling"
                                if async_control_context is None
                                else None
                            ),
                        }
                    )
                async_raw_plan_result = None
                async_raw_plan_revalidation = None

            # Re-certify an unchanged maneuver independently of route search.
            # Only a fresh full-primitive sweep can renew it, before expiry and
            # within the original hard deadline. The command-time stopping
            # guard remains independent below.
            if (
                direct_route
                and active_recovery_decision is not None
                and active_recovery_decision.selected is not None
                and not raw_hold_active
                and not raw_path_unqualified
                and not path_switch_zero_this_cycle
                and not stopped_raw_handoff_pending
            ):
                renewal_due = getattr(active_recovery_planner, "renewal_due", None)
                renew_selected = getattr(
                    active_recovery_planner, "renew_selected_primitive", None
                )
                renewal_now = monotonic()
                if (
                    callable(renewal_due)
                    and callable(renew_selected)
                    and renewal_due(renewal_now)
                ):
                    old_deadline = active_recovery_planner.lease_deadline_s
                    renewal_started = time.perf_counter()
                    renewed = renew_selected(
                        active_recovery_decision.selected,
                        collision_snapshot.points_by_source,
                        _goal_in_base_frame(pose, goal_pose),
                        current_pose_map=pose,
                        observation_time_s=renewal_now,
                        route_identity=direct_route_identity,
                        snapshot_fresh=(
                            0.0 <= renewal_now - collision_snapshot.acquired_at_s
                            <= COLLISION_SNAPSHOT_MAX_COMMAND_AGE_SECONDS
                        ),
                        previous_command=previous,
                        footprint=G1_COLLISION_FOOTPRINT,
                        stop_model=G1_COLLISION_STOP_MODEL,
                        self_return_exclusion=G1_SELF_RETURN_EXCLUSION,
                    )
                    trace.setdefault("active_recovery_command_renewals", []).append(
                        {
                            "elapsed_s": renewal_now - started,
                            "selected": active_recovery_decision.selected.name,
                            "renewed": renewed is not None,
                            "old_deadline_s": old_deadline,
                            "new_deadline_s": active_recovery_planner.lease_deadline_s,
                            "snapshot_identity": collision_snapshot.identity,
                            "duration_s": time.perf_counter() - renewal_started,
                            "full_current_sweep_required": True,
                            "original_hard_deadline_preserved": True,
                        }
                    )
                    now = monotonic()

            # No pending search or attempted renewal can extend an expired
            # lease. Expiry continues to force zero on this control cycle.
            if (
                direct_route
                and active_recovery_decision is not None
                and active_recovery_decision.selected is not None
            ):
                assert active_recovery_planner is not None
                selected_recovery = active_recovery_decision.selected
                lease_check = getattr(
                    active_recovery_planner, "lease_active", None
                )
                lease_error: str | None = None
                try:
                    recovery_lease_is_live = bool(
                        callable(lease_check) and lease_check(now)
                    )
                except Exception as error:
                    recovery_lease_is_live = False
                    lease_error = f"{type(error).__name__}: {error}"
                if not recovery_lease_is_live:
                    recovery_lease_expired_this_cycle = True
                    raw_planning_control_epoch += 1
                    retire_recovery = getattr(
                        active_recovery_planner,
                        "retire_active_primitive",
                        None,
                    )
                    if callable(retire_recovery):
                        retire_recovery(
                            current_pose_map=pose,
                            observation_time_s=now,
                            route_identity=direct_route_identity,
                        )
                    else:
                        active_recovery_planner.reset()
                    active_recovery_decision = None
                    active_recovery_key = None
                    active_recovery_map_path = None
                    stopped_raw_handoff_pending = False
                    stopped_raw_handoff_source_stamps = None
                    stopped_raw_handoff_snapshot_identity = None
                    assert raw_path_switch is not None
                    raw_path_switch.invalidate()
                    raw_path_unqualified = True
                    raw_final_yaw_armed = False
                    next_raw_path_replan = min(next_raw_path_replan, now)
                    trace.setdefault(
                        "active_recovery_lease_expirations", []
                    ).append(
                        {
                            "elapsed_s": now - started,
                            "selected": selected_recovery.name,
                            "lease_error": lease_error,
                            "pending_async_plan": bool(
                                raw_planning_worker is not None
                                and raw_planning_worker.pending
                            ),
                            "command_count_before_zero": command_count,
                            "control_epoch_after_expiry": (
                                raw_planning_control_epoch
                            ),
                            "action": (
                                "zero_hold_clear_recovery_and_request_replan"
                            ),
                        }
                    )

            if direct_route and (
                raw_path_unqualified or path_switch_zero_this_cycle
            ):
                collision_guard = None
                stop_reason = (
                    "active recovery lease expired at its bounded endpoint"
                    if recovery_lease_expired_this_cycle
                    else (
                        "material raw path switch"
                        if path_switch_zero_this_cycle
                        else "waiting for stable costmap-free raw path"
                    )
                )
                try:
                    collision_guard = _evaluate_compat_collision_snapshot(
                        source,
                        collision_snapshot,
                        monotonic(),
                        0.0,
                        0.0,
                        previous[0],
                        previous[2],
                        previous_vy_mps=previous[1],
                    )
                except CollisionGuardRecheck as error:
                    revoke_raw_prefix_commitment(
                        "raw route qualification guard could not certify zero",
                        now,
                    )
                    if raw_path_switch is not None:
                        raw_path_switch.invalidate()
                        raw_final_yaw_armed = False
                    stopped_raw_handoff_pending = False
                    stopped_raw_handoff_source_stamps = None
                    stopped_raw_handoff_snapshot_identity = None
                    raw_path_unqualified = True
                    raw_hold_active = True
                    raw_clear_since = None
                    stop_reason = str(error)
                    collision_guard = source.last_collision_guard
                    hold_event = {
                        "elapsed_s": now - started,
                        **source.last_collision_guard,
                    }
                    trace.setdefault("raw_guard_holds", []).append(hold_event)
                    if isinstance(error, CollisionGuardAvailabilityRecheck):
                        trace.setdefault("raw_availability_holds", []).append(
                            dict(hold_event)
                        )
                previous_mode = "track"
                send_zero("raw-cloud route qualification hold")
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": "RAW_PATH_RECHECK",
                        "stop_reason": stop_reason,
                        "collision_guard": collision_guard,
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        "goal_distance_m": math.hypot(
                            goal_pose[0] - pose[0], goal_pose[1] - pose[1]
                        ),
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue

            active_endpoint_is_terminal = (
                route_terminal
                if not direct_route
                else bool(
                    active_raw_path is not None
                    and active_raw_path.endpoint_is_terminal
                    and raw_final_yaw_armed
                )
            )
            recovery_command_active = bool(
                direct_route
                and active_recovery_decision is not None
                and active_recovery_decision.selected is not None
            )
            if recovery_command_active:
                assert active_recovery_decision is not None
                selected_recovery = active_recovery_decision.selected
                assert selected_recovery is not None
                recovery_path_map = (
                    active_recovery_map_path
                    if active_recovery_map_path is not None
                    else _recovery_path_to_map(pose, selected_recovery)
                )
                goal_distance = math.hypot(
                    goal_pose[0] - pose[0], goal_pose[1] - pose[1]
                )
                goal_base_xy = _goal_in_base_frame(pose, goal_pose)
                recovery_command = blend_recovery_command(
                    previous,
                    selected_recovery.command,
                    dt_s=COMMAND_PERIOD_SECONDS,
                    linear_accel_limit_mps2=LINEAR_ACCEL_LIMIT_MPS2,
                    angular_accel_limit_rad_s2=ANGULAR_ACCEL_LIMIT_RAD_S2,
                )
                command = TrackingCommand(
                    mode=f"active_{active_recovery_decision.state.lower()}",
                    vx_mps=recovery_command[0],
                    vy_mps=recovery_command[1],
                    omega_rad_s=recovery_command[2],
                    heading_error_rad=math.atan2(
                        goal_base_xy[1], goal_base_xy[0]
                    ),
                    goal_distance_m=goal_distance,
                    remaining_path_m=goal_distance,
                    cross_track_m=0.0,
                    lookahead=recovery_path_map[-1],
                )
                active_endpoint_is_terminal = False
            else:
                command = tracking_command(
                    pose,
                    goal_pose,
                    source.path_points,
                    previous_command=previous,
                    previous_mode=previous_mode,
                    dt_s=COMMAND_PERIOD_SECONDS,
                    lookahead_m=LOOKAHEAD_M,
                    path_endpoint_is_terminal=active_endpoint_is_terminal,
                )
            if (
                direct_route
                and not recovery_command_active
                and not active_endpoint_is_terminal
                and command.mode == "rotate"
            ):
                # ``mode=rotate`` is the tracker request even while its slew
                # limiter is still bleeding off a prior forward command. Do
                # not wait for vx to become numerically zero: that drove the
                # learned gait through its unstable sub-0.10 m/s band before
                # the old handoff fired. Route the pivot to a bounded raw
                # recovery primitive immediately.
                revoke_raw_prefix_commitment(
                    "ordinary tracker requested nonterminal rotation",
                    now,
                )
                assert raw_path_switch is not None
                raw_path_switch.invalidate()
                active_raw_path = None
                raw_path_unqualified = True
                raw_final_yaw_armed = False
                next_raw_path_replan = min(next_raw_path_replan, now)
                send_zero("bounded reorientation required")
                trace.setdefault("bounded_reorientation_handoffs", []).append(
                    {
                        "elapsed_s": now - started,
                        "reason": (
                            "ordinary nonterminal tracker rotation was "
                            "redirected to active recovery"
                        ),
                        "requested_omega_rad_s": command.omega_rad_s,
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                    }
                )
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": "BOUNDED_REORIENTATION_HANDOFF",
                        "stop_reason": (
                            "nonterminal rotation requires a bounded "
                            "raw-swept recovery primitive"
                        ),
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue
            if final_yaw_response_watchdog.evaluate(now, command.mode, pose[2]):
                no_response_age_s = final_yaw_response_watchdog.age_s(now)
                no_response_reason = (
                    "terminal yaw command produced less than "
                    f"{math.degrees(FINAL_YAW_RESPONSE_MIN_PROGRESS_RAD):.2f} "
                    f"deg measured rotation in {no_response_age_s:.3f} s; "
                    "zero held instead of increasing angular authority"
                )
                trace.setdefault("final_yaw_response_failures", []).append(
                    {
                        "elapsed_s": now - started,
                        "reason": no_response_reason,
                        "yaw_error_deg": math.degrees(
                            command.heading_error_rad
                        ),
                        "commanded_omega_rad_s": command.omega_rad_s,
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                    }
                )
                send_zero("terminal yaw response failure")
                raise SafetyAbort(no_response_reason)
            if (
                not recovery_command_active
                and command.cross_track_m > MAX_PATH_CROSS_TRACK_M
            ):
                raise SafetyAbort(
                    f"path cross-track error {command.cross_track_m:.3f} m "
                    f"exceeds {MAX_PATH_CROSS_TRACK_M:.2f} m"
                )
            progress_goal_distance = (
                math.hypot(goal_pose[0] - pose[0], goal_pose[1] - pose[1])
                if direct_route
                else command.goal_distance_m
            )
            best_goal_distance = min(best_goal_distance, progress_goal_distance)
            goal_progress_watchdog_active = bool(
                not recovery_command_active
                or (
                    active_recovery_decision is not None
                    and active_recovery_decision.state == ACTIVE_RECOVERY_DIRECT
                )
            )
            if goal_progress_watchdog_active and progress_watchdog.evaluate(
                now, command.mode, progress_goal_distance
            ):
                raise SafetyAbort(
                    "stalled on the reviewed route: less than "
                    f"{STALL_IMPROVEMENT_M:.3f} m progress in "
                    f"{STALL_WINDOW_SECONDS:.1f} active s"
                )

            endpoint_mode = (
                "arrived" if active_endpoint_is_terminal else "horizon_stop"
            )
            endpoint_result: dict[str, Any] | None = None
            if not recovery_command_active and command.mode == endpoint_mode:
                if arrival_started is None:
                    arrival_started = now
                velocity = (0.0, 0.0, 0.0)
                if (
                    (active_endpoint_is_terminal or not direct_route)
                    and now - arrival_started >= ARRIVAL_HOLD_SECONDS
                ):
                    terminal_reason = (
                        "goal position and yaw tolerance held at final reviewed "
                        "endpoint"
                    )
                    staging_reason = (
                        "non-terminal staging endpoint reached and held stopped; "
                        "final mission target was not reached and a new reviewed "
                        "route is required"
                    )
                    endpoint_result = {
                        "status": "success" if route_terminal else "staging_reached",
                        "reason": terminal_reason if route_terminal else staging_reason,
                        "goal_distance_m": command.goal_distance_m,
                        "yaw_error_rad": command.heading_error_rad,
                        "command_count": command_count,
                    }
                elif direct_route and not active_endpoint_is_terminal:
                    if (
                        active_raw_path is not None
                        and active_raw_path.endpoint_is_terminal
                    ):
                        # Translation was certified as a nonterminal rollout.
                        # This guarded zero is the only transition that arms
                        # terminal final-yaw handling on the next cycle.
                        raw_final_yaw_armed = True
                        arrival_started = None
                    else:
                        # A rolling local horizon is not a staging endpoint.
                        # Hold zero and force a current-snapshot refresh
                        # immediately.
                        revoke_raw_prefix_commitment(
                            "committed raw prefix reached its local horizon",
                            now,
                        )
                        if raw_path_switch is not None:
                            raw_path_switch.invalidate()
                        raw_path_unqualified = True
                        raw_final_yaw_armed = False
                        next_raw_path_replan = min(next_raw_path_replan, now)
            else:
                arrival_started = None
                velocity = (
                    command.vx_mps,
                    command.vy_mps,
                    command.omega_rad_s,
                )

            command_snapshot_refresh: dict[str, Any] | None = None
            try:
                command_guard_started_at = (
                    monotonic()
                    if callable(
                        getattr(source, "acquire_collision_snapshot", None)
                    )
                    else now
                )
                collision_snapshot, command_snapshot_refresh = (
                    _refresh_collision_snapshot_for_command(
                        source,
                        collision_snapshot,
                        command_guard_started_at,
                    )
                )
                if command_snapshot_refresh is not None:
                    trace.setdefault(
                        "command_boundary_snapshot_refreshes", []
                    ).append(
                        {
                            "elapsed_s": command_guard_started_at - started,
                            **command_snapshot_refresh,
                        }
                    )
                collision_guard = _evaluate_compat_collision_snapshot(
                    source,
                    collision_snapshot,
                    monotonic(),
                    velocity[0],
                    velocity[2],
                    previous[0],
                    previous[2],
                    vy_mps=velocity[1],
                    previous_vy_mps=previous[1],
                )
            except CollisionGuardRecheck as error:
                raw_planning_control_epoch += 1
                availability_lapse = isinstance(
                    error, CollisionGuardAvailabilityRecheck
                )
                if not raw_hold_active:
                    hold_label = (
                        "RAW DATA HOLD"
                        if availability_lapse
                        else "RAW GUARD HOLD"
                    )
                    print(
                        f"[{hold_label}] Zero commanded; waiting for both "
                        f"sources to remain clear: {error}",
                        flush=True,
                    )
                raw_hold_active = True
                raw_clear_since = None
                if not availability_lapse:
                    revoke_raw_prefix_commitment(
                        "exact-time raw swept-volume guard vetoed the command", now
                    )
                active_recovery_decision = None
                active_recovery_key = None
                active_recovery_map_path = None
                stopped_raw_handoff_pending = False
                stopped_raw_handoff_source_stamps = None
                stopped_raw_handoff_snapshot_identity = None
                if raw_path_switch is not None and not availability_lapse:
                    raw_path_switch.invalidate()
                    raw_path_unqualified = True
                    raw_final_yaw_armed = False
                elif raw_path_switch is not None:
                    raw_path_unqualified = active_raw_path is None
                previous_mode = "track"
                send_zero("raw collision guard hold")
                hold_event = {
                    "elapsed_s": now - started,
                    **source.last_collision_guard,
                }
                trace.setdefault("raw_guard_holds", []).append(hold_event)
                if availability_lapse:
                    trace.setdefault("raw_availability_holds", []).append(
                        dict(hold_event)
                    )
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": "RAW_GUARD_HOLD",
                        "stop_reason": str(error),
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue

            if raw_hold_active:
                if raw_clear_since is None:
                    raw_clear_since = now
                if now - raw_clear_since < RAW_CLEAR_RESUME_SECONDS:
                    send_zero("raw collision guard clear hold")
                    trace["samples"].append(
                        {
                            "elapsed_s": now - started,
                            "mode": "hold_zero",
                            "phase": "RAW_CLEAR_CONFIRMING",
                            "stop_reason": (
                                "both raw sources clear; confirming continuous "
                                "clear interval"
                            ),
                            "collision_guard": collision_guard,
                            "map_pose": {
                                "x": pose[0],
                                "y": pose[1],
                                "yaw": pose[2],
                            },
                            **ages,
                        }
                    )
                    next_send += COMMAND_PERIOD_SECONDS
                    delay = min(next_send, deadline) - monotonic()
                    if delay > 0.0:
                        sleep(delay)
                    continue
                raw_hold_active = False
                print(
                    "[RAW GUARD RESUME] Both sources remained clear for "
                    f"{RAW_CLEAR_RESUME_SECONDS:.2f} s; continuous tracking resumed.",
                    flush=True,
                )

            proximity_speed_governor: dict[str, Any] | None = None
            if direct_route:
                velocity, proximity_speed_governor = (
                    _apply_proximity_translation_taper(velocity, collision_guard)
                )
                if proximity_speed_governor["active"]:
                    # Keep watchdog/progress evidence bound to the command
                    # that will actually be sent, not the faster command that
                    # the exact raw guard conservatively certified above.
                    command = replace(
                        command,
                        vx_mps=velocity[0],
                        vy_mps=velocity[1],
                    )

            # Guard evaluation itself scales with cloud size.  Recheck the
            # command-boundary join after that computation and immediately
            # before the RPC; even a just-refreshed snapshot that crossed the
            # 0.20 s bound cannot authorize one command.
            try:
                _require_collision_snapshot_command_age(
                    source, collision_snapshot, monotonic()
                )
            except CollisionGuardAvailabilityRecheck as error:
                raw_planning_control_epoch += 1
                raw_hold_active = True
                raw_clear_since = None
                active_recovery_decision = None
                active_recovery_key = None
                active_recovery_map_path = None
                stopped_raw_handoff_pending = False
                stopped_raw_handoff_source_stamps = None
                stopped_raw_handoff_snapshot_identity = None
                if raw_path_switch is not None:
                    raw_path_unqualified = active_raw_path is None
                previous_mode = "track"
                send_zero("expired frozen collision snapshot hold")
                hold_event = {
                    "elapsed_s": now - started,
                    **source.last_collision_guard,
                }
                trace.setdefault("raw_guard_holds", []).append(hold_event)
                trace.setdefault("raw_availability_holds", []).append(
                    dict(hold_event)
                )
                trace["samples"].append(
                    {
                        "elapsed_s": now - started,
                        "mode": "hold_zero",
                        "phase": "RAW_SNAPSHOT_EXPIRED_BEFORE_RPC",
                        "stop_reason": str(error),
                        "map_pose": {
                            "x": pose[0],
                            "y": pose[1],
                            "yaw": pose[2],
                        },
                        **ages,
                    }
                )
                next_send += COMMAND_PERIOD_SECONDS
                delay = min(next_send, deadline) - monotonic()
                if delay > 0.0:
                    sleep(delay)
                continue

            if stop_request is not None:
                stop_request.raise_if_requested()
            base.walk_safety._rpc_code(
                client.SetVelocity(*velocity, WATCHDOG_SECONDS),
                f"raw-guarded reviewed-path request {command_count + 1}",
            )
            command_count += 1
            if (
                recovery_command_active
                and active_recovery_decision is not None
                and active_recovery_decision.selected is not None
                and _startup_sweep_rpc_matches_selected_primitive(
                    active_recovery_decision.selected.name,
                    velocity,
                )
            ):
                record_sweep_rpc = getattr(
                    active_recovery_planner,
                    "record_executed_startup_command",
                    None,
                )
                if callable(record_sweep_rpc) and record_sweep_rpc(
                    active_recovery_decision.selected.name,
                    pose,
                    now,
                ):
                    # Supersede a worker forked before this physical RPC.  Its
                    # copied planner cannot overwrite newly acknowledged
                    # executor evidence when it eventually finishes.
                    raw_planning_control_epoch += 1
                    trace.setdefault(
                        "startup_observation_execution_events", []
                    ).append(
                        {
                            "elapsed_s": now - started,
                            "event": "nonzero_rpc_acknowledged",
                            "primitive": (
                                active_recovery_decision.selected.name
                            ),
                            "map_pose": {
                                "x": pose[0],
                                "y": pose[1],
                                "yaw": pose[2],
                            },
                            "control_epoch_after_ack": (
                                raw_planning_control_epoch
                            ),
                        }
                    )
            progress_watchdog.mark_sent(command.mode, command.vx_mps)
            final_yaw_response_watchdog.mark_sent(
                now, command.mode, pose[2], command.omega_rad_s
            )
            sample = _sample_record(now - started, pose, command, source, ages)
            sample.update(
                {
                    "phase": (
                        "ACTIVE_PLANAR_RECOVERY"
                        if recovery_command_active
                        else "RAW_GUARDED_TRACKING"
                    ),
                    "collision_guard": collision_guard,
                    "command_boundary_snapshot_refresh": (
                        command_snapshot_refresh
                    ),
                    "proximity_speed_governor": proximity_speed_governor,
                    "active_translation_no_progress_s": progress_watchdog.age_s(now),
                    "final_yaw_no_response_s": (
                        final_yaw_response_watchdog.age_s(now)
                    ),
                }
            )
            trace["samples"].append(sample)
            previous = velocity
            previous_mode = command.mode
            if endpoint_result is not None:
                # Completion is certified only after this cycle's raw sources
                # are fresh/CLEAR and its zero RPC succeeds.  A staging stop
                # therefore cannot bypass the same command-boundary guard used
                # while the robot is moving.
                trace["final_map_pose"] = {
                    "x": pose[0],
                    "y": pose[1],
                    "yaw": pose[2],
                    "yaw_deg": math.degrees(pose[2]),
                }
                endpoint_result["command_count"] = command_count
                return endpoint_result
            if not first_nonzero_reported and (
                velocity[0] != 0.0
                or velocity[1] != 0.0
                or velocity[2] != 0.0
            ):
                first_nonzero_reported = True
                print(
                    f"[MOTION ACTIVE] First nonzero command sent at "
                    f"{now - started:.2f} s.",
                    flush=True,
                )
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)
        raise SafetyAbort(
            f"mission timeout after {max_duration_s:.1f} s; best goal distance "
            f"{best_goal_distance:.3f} m"
        )
    finally:
        try:
            _finish_execution_safely(
                client,
                source,
                trace,
                monotonic=monotonic,
                sleep=sleep,
                stop_request=stop_request,
                preserve_primary=sys.exc_info()[0] is not None,
            )
        finally:
            if raw_planning_worker is not None:
                shutdown_record = raw_planning_worker.close()
                trace.setdefault("async_raw_planning", []).append(
                    {
                        "elapsed_s": monotonic() - started,
                        "outcome": "worker_shutdown",
                        **shutdown_record,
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
    route_group = parser.add_mutually_exclusive_group()
    route_group.add_argument(
        "--initial-plan",
        help="immutable reviewed global route used by rolling local horizons",
    )
    route_group.add_argument(
        "--direct-plan",
        help="strict costmap-independent direct-route v1 artifact",
    )
    parser.add_argument("--output")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feet-loaded", action="store_true")
    parser.add_argument("--harness", action="store_true")
    parser.add_argument(
        "--clear-area",
        action="store_true",
        help="attest that the test area has no people/fixed hazards and only a lightweight movable test obstacle",
    )
    parser.add_argument("--operator-ready", action="store_true")
    parser.add_argument(
        "--require-fused-obstacle-guard",
        action="store_true",
        help="require exact-time MID-360 plus RGB-D swept-footprint clearance",
    )
    parser.add_argument("--confirmation", default="")
    return parser


def _software_provenance_manifest() -> dict[str, Any]:
    """Hash the motion-policy sources for exact, read-only trace comparison."""

    source_files = {
        "g1_continuous_path_follower": Path(__file__).resolve(),
        "active_local_recovery": (
            NAV_PACKAGE_SOURCE / "g1_nav_dashboard" / "active_local_recovery.py"
        ),
        "continuous_tracking": (
            NAV_PACKAGE_SOURCE / "g1_nav_dashboard" / "continuous_tracking.py"
        ),
        "raw_prefix_continuation": (
            NAV_PACKAGE_SOURCE / "g1_nav_dashboard" / "raw_prefix_continuation.py"
        ),
        "stable_raw_cloud_detour": (
            NAV_PACKAGE_SOURCE / "g1_nav_dashboard" / "stable_raw_cloud_detour.py"
        ),
        "raw_cloud_detour": (
            NAV_PACKAGE_SOURCE / "g1_nav_dashboard" / "raw_cloud_detour.py"
        ),
        "local_collision_geometry": (
            NAV_PACKAGE_SOURCE
            / "g1_nav_dashboard"
            / "local_collision_geometry.py"
        ),
        "obstacle_track_memory": (
            NAV_PACKAGE_SOURCE / "g1_nav_dashboard" / "obstacle_track_memory.py"
        ),
    }
    records: dict[str, Any] = {}
    for component, source_path in source_files.items():
        try:
            payload = source_path.read_bytes()
        except OSError as error:
            records[component] = {
                "path": str(source_path),
                "sha256": None,
                "size_bytes": None,
                "read_error": f"{type(error).__name__}: {error}",
            }
            continue
        records[component] = {
            "path": str(source_path),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "read_error": None,
        }
    return {
        "schema_version": 1,
        "authority": "diagnostic_only_no_motion_authority",
        "components": records,
    }


def _new_trace(
    args: argparse.Namespace,
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    duration: float,
) -> dict[str, Any]:
    direct_route = bool(args.direct_plan)
    return {
        "schema_version": 2,
        "scope": (
            "supervised_direct_sensor_guarded_route"
            if direct_route
            else "supervised_continuous_nav2_path"
        ),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "ended_at_utc": None,
        "status": "starting",
        "reason": "",
        "software_provenance": _software_provenance_manifest(),
        "interface": args.interface,
        "mission_start": {"x": start[0], "y": start[1], "yaw": start[2]},
        "goal": {"x": goal[0], "y": goal[1], "yaw": goal[2]},
        "max_duration_s": duration,
        "topics": {
            "odom": ODOM_TOPIC,
            "ready": None if direct_route else READY_TOPIC,
            "planner": None if direct_route else ACTION_NAME,
            "runtime_path": RAW_PATH_TOPIC if direct_route else None,
            "mid360_obstacles": MID360_OBSTACLE_TOPIC,
            "rgbd_obstacles": RGBD_OBSTACLE_TOPIC,
        },
        "route_authority": {
            "kind": "operator_direct" if direct_route else "planner_reviewed",
            "planner_used": not direct_route,
            "costmap_used": not direct_route,
        },
        "required_state": {"fsm_id": REQUIRED_FSM_ID, "fsm_mode": REQUIRED_START_MODE},
        "policy": {
            "execution_mode": (
                "costmap_free_receding_raw_cloud_route"
                if direct_route
                else "reviewed_route_with_per_command_raw_collision_guard"
            ),
            "planner_used": not direct_route,
            "costmap_used": not direct_route,
            "raw_cloud_route_generator_used": direct_route,
            "raw_cloud_route_refresh_period_s": (
                RAW_PATH_REPLAN_PERIOD_SECONDS if direct_route else None
            ),
            "raw_obstacle_persistence_horizon_s": (
                G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.evidence_horizon_s
                if direct_route
                and G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.enable_persistent_points
                else None
            ),
            "raw_obstacle_minimum_persistent_observations": (
                G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.minimum_persistent_observations
                if direct_route
                and G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.enable_persistent_points
                else None
            ),
            "raw_point_cloud_accumulation_enabled": bool(
                direct_route
                and G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.enable_persistent_points
            ),
            "obstacle_track_memory": (
                {
                    "enabled": True,
                    "authority": "shadow_only_no_motion_authority",
                    "stores_raw_points": False,
                    "update_trigger": (
                        "completed_unique_raw_planning_sensor_generation"
                    ),
                    "deduplication_key": "raw_source_gid_and_stamp_pair",
                    "cluster_source": (
                        "exact_snapshot_before_temporal_persistence"
                    ),
                    "alpha": G1_ALPHA_BETA_TRACK_CONFIG.alpha,
                    "beta": G1_ALPHA_BETA_TRACK_CONFIG.beta,
                    "config": asdict(G1_ALPHA_BETA_TRACK_CONFIG),
                    "static_enter_speed_mps": (
                        G1_ALPHA_BETA_TRACK_CONFIG.static_enter_speed_mps
                    ),
                    "moving_enter_speed_mps": (
                        G1_ALPHA_BETA_TRACK_CONFIG.moving_enter_speed_mps
                    ),
                }
                if direct_route
                else None
            ),
            "raw_detour_side_latching": direct_route,
            "raw_blocked_debounce_enabled": False,
            "raw_initial_route_confirm_s": (
                RAW_PATH_INITIAL_CONFIRM_SECONDS if direct_route else None
            ),
            "raw_initial_route_confirm_samples": (
                RAW_PATH_INITIAL_CONFIRM_SAMPLES if direct_route else None
            ),
            "raw_alternative_route_confirm_s": (
                RAW_PATH_SWITCH_CONFIRM_SECONDS if direct_route else None
            ),
            "raw_alternative_route_confirm_samples": (
                RAW_PATH_SWITCH_CONFIRM_SAMPLES if direct_route else None
            ),
            "pending_nonblocked_alternative_keeps_incumbent": direct_route,
            "all_certified_raw_prefixes_map_fixed_until_endpoint": False,
            "raw_prefix_successor_progress_fraction": 0.75 if direct_route else None,
            "raw_prefix_successor_requires_two_fresh_source_pairs": direct_route,
            "raw_prefix_moving_handoff_requires_current_rollout": direct_route,
            "recovery_context_uses_adjacent_execution_odometry": direct_route,
            "same_primitive_renewal_independent_of_route_search": direct_route,
            "committed_prefix_revocation_authority": (
                "certified_75pct_successor_endpoint_exact_time_sweep_or_pose_contract_loss"
                if direct_route
                else None
            ),
            "runtime_path_topic": RAW_PATH_TOPIC if direct_route else None,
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
            "goal_yaw_exit_tolerance_deg": math.degrees(
                GOAL_YAW_EXIT_TOLERANCE_RAD
            ),
            "terminal_alignment_policy": (
                "position first; pure final-yaw rotation only inside the goal "
                "region; arrived hold uses bounded position/yaw hysteresis"
            ),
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
            "lateral_velocity_enabled": bool(direct_route),
            "active_local_recovery_enabled": bool(direct_route),
            "active_recovery_max_lateral_mps": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.lateral_speed_mps
                if direct_route
                else None
            ),
            "active_recovery_max_reverse_mps": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.reverse_speed_mps
                if direct_route
                else None
            ),
            "active_recovery_rotate_rate_rad_s": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.rotate_rate_rad_s
                if direct_route
                else None
            ),
            "active_recovery_rotation_residual_clearance_m": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.rotation_required_clearance_m
                if direct_route
                else None
            ),
            "active_recovery_prefers_lateral_before_rotation": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.prefer_lateral_before_rotation
                if direct_route
                else None
            ),
            "active_recovery_coupled_vx_vy_yaw_enabled": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.enable_coupled_recovery_commands
                if direct_route
                else None
            ),
            "active_recovery_rotation_first_goal_bearing_deg": (
                math.degrees(
                    G1_ACTIVE_LOCAL_RECOVERY_CONFIG.rotation_first_goal_bearing_rad
                )
                if direct_route
                else None
            ),
            "startup_observation_sweep_deg": (
                math.degrees(
                    G1_ACTIVE_LOCAL_RECOVERY_CONFIG.startup_observation_sweep_rad
                )
                if direct_route
                else None
            ),
            "blocked_front_shift_bonus": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.blocked_front_shift_bonus
                if direct_route
                else None
            ),
            "clear_front_heading_rotation_bonus": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.clear_front_heading_rotation_bonus
                if direct_route
                else None
            ),
            "clear_front_lateral_penalty": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.clear_front_lateral_penalty
                if direct_route
                else None
            ),
            "active_recovery_mission_max_goal_regression_m": (
                G1_ACTIVE_LOCAL_RECOVERY_CONFIG.mission_max_goal_regression_m
                if direct_route
                else None
            ),
            "active_recovery_selection_order": (
                "blocked front: shift/coupled shift; clear front: heading-"
                "improving rotation over repeated lateral drift; then direct"
                if direct_route
                else None
            ),
            "leg_self_return_radius_m": (
                G1_SELF_RETURN_EXCLUSION.leg_radius_m if direct_route else None
            ),
            "background_global_replanning_enabled": False,
            "background_raw_route_planning_enabled": direct_route,
            "background_raw_route_max_in_flight": 1 if direct_route else 0,
            "live_current_pose_route_refresh_enabled": direct_route,
            "planned_intermediate_stops": 0,
            "material_raw_route_switch_requires_zero": direct_route,
            "local_prefix_runtime_gate": False,
            "local_prefix_role": (
                "costmap_free_raw_cloud_receding_path"
                if direct_route
                else "plan-only stopped detour preview"
            ),
            "rolling_local_grid_topic": None if direct_route else LOCAL_GRID_TOPIC,
            "raw_clear_resume_hold_s": RAW_CLEAR_RESUME_SECONDS,
            "short_term_raw_obstacle_memory_s": 0.0 if direct_route else None,
            "short_term_raw_obstacle_memory_frame": None,
            "short_term_raw_obstacle_memory_is_costmap": False,
            "proximity_translation_speed_governor": (
                {
                    "minimum_residual_clearance_m": (
                        PROXIMITY_TAPER_MINIMUM_RESIDUAL_CLEARANCE_M
                    ),
                    "full_speed_residual_clearance_m": (
                        PROXIMITY_TAPER_START_RESIDUAL_CLEARANCE_M
                    ),
                    "minimum_translation_scale": (
                        PROXIMITY_TAPER_MINIMUM_TRANSLATION_SCALE
                    ),
                    "clearance_contract_changed": False,
                }
                if direct_route
                else None
            ),
            "command_required_residual_clearance_m": (
                G1_COMMAND_REQUIRED_CLEARANCE_M if direct_route else None
            ),
            "rotation_command_required_residual_clearance_m": (
                G1_ROTATION_COMMAND_REQUIRED_CLEARANCE_M
                if direct_route
                else None
            ),
            "raw_initial_ready_timeout_s": RAW_INITIAL_READY_TIMEOUT_SECONDS,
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
            "final_yaw_response_window_s": FINAL_YAW_RESPONSE_WINDOW_SECONDS,
            "final_yaw_response_min_progress_deg": math.degrees(
                FINAL_YAW_RESPONSE_MIN_PROGRESS_RAD
            ),
            "final_yaw_no_response_action": "zero_and_abort_without_rate_boost",
            "odom_receive_zero_hold_seconds": ODOM_RECEIVE_STALE_SECONDS,
            "odom_header_zero_hold_seconds": ODOM_HEADER_STALE_SECONDS,
            "odom_max_pose_jump_m": CONTINUOUS_MAX_ODOM_POSE_JUMP_M,
            "odom_reacquire_receive_seconds": ODOM_QUALIFY_RECEIVE_SECONDS,
            "odom_reacquire_header_seconds": ODOM_QUALIFY_HEADER_SECONDS,
            "odom_reacquire_sample_count": ODOM_QUALIFY_SAMPLE_COUNT,
            "odom_reacquire_span_seconds": ODOM_QUALIFY_SPAN_SECONDS,
            "odom_no_advance_abort_seconds": ODOM_NO_ADVANCE_ABORT_SECONDS,
            "odom_reacquire_abort_seconds": ODOM_REACQUIRE_ABORT_SECONDS,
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
                "height_band_m": [
                    G1_COLLISION_FOOTPRINT.ground_rejection_clearance_m,
                    G1_COLLISION_FOOTPRINT.physical_body_height_m,
                ],
                "height_reference": "physical height above qualified floor",
                "floor_z_in_base_m": G1_COLLISION_FOOTPRINT.floor_z_in_base_m,
                "absolute_base_z_band_m": [
                    G1_COLLISION_FOOTPRINT.collision_min_z_in_base_m,
                    G1_COLLISION_FOOTPRINT.physical_body_top_z_in_base_m,
                ],
                "semantics": (
                    "either source blocks; transient sample/freshness/TF lapses "
                    "hold zero and reacquire; endpoint/type/GID/frame/decode/"
                    "malformed violations abort"
                ),
                "qualification": "provisional shadow/static-obstacle qualification required",
            },
        },
        "samples": [],
        "path_updates": [],
        "async_raw_planning": [],
        # These keys exist even if startup aborts before a planner result is
        # available.  A saved direct-route trace can therefore distinguish a
        # real zero-observation mission from legacy/missing instrumentation.
        "obstacle_track_observations": [] if direct_route else None,
        "obstacle_track_memory_summary": (
            _new_shadow_obstacle_memory_summary() if direct_route else None
        ),
        "active_recovery_lease_expirations": [],
        "raw_path_decisions": [],
        "raw_guard_holds": [],
        "raw_availability_holds": [],
        "odom_reacquire_holds": [],
        "odom_reacquisitions": [],
        "fsm_samples": [],
    }


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    start_raw = (args.mission_start_x, args.mission_start_y, args.mission_start_yaw)
    goal_raw = (args.goal_x, args.goal_y, args.goal_yaw)
    try:
        start, goal, duration = _normalize_mission_request(
            start_raw, goal_raw, args.max_duration
        )
        trace_path = _resolve_trace_path(args.output)
        reviewed_plan = None
        direct_plan = None
        if args.initial_plan:
            reviewed_plan = load_reviewed_plan(args.initial_plan, start, goal)
        elif args.direct_plan:
            direct_plan = load_direct_plan(args.direct_plan, start, goal)
        execution_plan = direct_plan if direct_plan is not None else reviewed_plan
        execution_goal = execution_plan.route_endpoint if execution_plan else goal
        if direct_plan is not None:
            start, execution_goal, duration = validate_direct_mission_request(
                start,
                direct_plan.planned_from,
                execution_goal,
                duration,
            )
        else:
            start, execution_goal, duration = validate_mission_request(
                start, execution_goal, duration
            )
    except (OSError, ValueError, FileExistsError) as error:
        print(f"[INVALID] {error}")
        return 2

    print(
        "G1 direct sensor-guarded path-follower plan"
        if direct_plan is not None
        else "G1 continuous Nav2 path-follower plan"
    )
    print(f"  map start: ({start[0]:+.3f}, {start[1]:+.3f}, {math.degrees(start[2]):+.1f} deg)")
    print(f"  final target: ({goal[0]:+.3f}, {goal[1]:+.3f}, {math.degrees(goal[2]):+.1f} deg)")
    print(
        "  execution endpoint: "
        f"({execution_goal[0]:+.3f}, {execution_goal[1]:+.3f}, "
        f"{math.degrees(execution_goal[2]):+.1f} deg)"
    )
    print(
        f"  control: {CONTROL_HZ:.0f} Hz, "
        f"{-MAX_REVERSE_MPS:.2f} <= vx <= {MAX_FORWARD_MPS:.2f}, "
        f"|vy|<= 0.15, omega<= {MAX_ROTATE_OMEGA_RAD_S:.2f}"
    )
    route_description = (
        "costmap-free raw geometry reevaluated from live x/y/yaw at 5 Hz"
        if direct_plan is not None
        else "reviewed route fixed"
    )
    print(
        f"  execution: {route_description}; exact-time MID-360 + RGB-D "
        "stopping sweep before every command"
    )
    if direct_plan is not None:
        print(
            "  raw route states: CLEAR_DIRECT / DETOUR / ACTIVE_RECOVERY / "
            "BLOCKED; geometry changes switch while stopped"
        )
    print(f"  trace: {trace_path}")
    if not args.execute:
        if reviewed_plan is not None and reviewed_plan.staging:
            print(
                "  reviewed route: STAGING / NON-TERMINAL; reaching it is a "
                "mandatory stop, never mission completion"
            )
        print("[DRY RUN] No ROS/SDK import, DDS participant, trace, or robot command occurred.")
        return 0

    if execution_plan is None:
        print(
            "[REFUSED] physical execution requires exactly one valid "
            "--initial-plan or --direct-plan artifact"
        )
        return 2

    if not RAW_GUARDED_EXECUTION_RELEASED:
        print(
            "[REFUSED] physical execution is locked: the per-command raw "
            "collision guard has not been released"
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
    expected_confirmation = (
        DIRECT_CONFIRMATION if direct_plan is not None else CONFIRMATION
    )
    if args.confirmation != expected_confirmation:
        print(f"[REFUSED] provide --confirmation '{expected_confirmation}'")
        return 2

    trace = _new_trace(args, start, goal, duration)
    trace["execution_endpoint"] = {
        "x": execution_goal[0],
        "y": execution_goal[1],
        "yaw": execution_goal[2],
        "terminal": execution_plan.terminal,
    }
    source = None
    exit_code = 3
    stop_request = OperatorStopRequest()

    def _interrupt(signum: int, _frame: Any) -> None:
        # Never raise into a native SDK/ROS call.  The control loop observes
        # this flag at its next safe checkpoint (at most one 20 Hz period) and
        # then executes the redundant final-zero cleanup.
        stop_request.request(signum)

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        stop_request.raise_if_requested()
        base.planar.validate_interface(args.interface)
        sdk_root = base.planar.resolve_sdk_root(args.sdk_root)
        _configure_local_ros_environment()
        with base.CommandOwnerLock(tool_name="g1_continuous_path_follower"):
            stop_request.raise_if_requested()
            initial_path = execution_plan.points
            initial_planned_from = execution_plan.planned_from
            source = NavigationSource(
                execution_goal,
                initial_path=initial_path,
                initial_path_planned_from=initial_planned_from,
                enable_nav2_features=direct_plan is None,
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
            if direct_plan:
                trace["direct_initial_plan"] = {
                    "path": str(direct_plan.path),
                    "schema_version": DIRECT_ROUTE_SCHEMA_VERSION,
                    "route_kind": direct_plan.route_kind,
                    "terminal": True,
                    "planner_used": False,
                    "costmap_used": False,
                    "planned_from": {
                        "x": direct_plan.planned_from[0],
                        "y": direct_plan.planned_from[1],
                        "yaw": direct_plan.planned_from[2],
                    },
                    "route_endpoint": {
                        "x": direct_plan.route_endpoint[0],
                        "y": direct_plan.route_endpoint[1],
                        "yaw": direct_plan.route_endpoint[2],
                    },
                    "point_count": len(initial_path),
                    "route_context_digest": direct_plan.route_context_digest,
                }
            sdk = base.planar.load_sdk(sdk_root)
            print(f"Verified SDK import: {sdk['origin']}")
            sdk["ChannelFactoryInitialize"](0, args.interface)
            client = sdk["LocoClient"]()
            client.SetTimeout(base.planar.RPC_TIMEOUT_SECONDS)
            client.Init()
            stop_request.raise_if_requested()
            fsm_id, fsm_mode = base.require_running_fsm(client)
            print(f"Verified start state: FSM {fsm_id}, fsm_mode {fsm_mode}")
            execution_options = {"route_terminal": execution_plan.terminal}
            if direct_plan is not None:
                execution_options["direct_route"] = True
            result = execute_raw_guarded_reviewed_path(
                client,
                source,
                start,
                execution_goal,
                duration,
                trace,
                stop_request=stop_request,
                **execution_options,
            )
            stop_request.raise_if_requested()
            trace["status"] = result["status"]
            trace["reason"] = result["reason"]
            completion_label = (
                "COMPLETE"
                if result["status"] == "success"
                else "STAGING STOP"
            )
            print(
                f"[{completion_label}] {result['reason']}; remaining "
                f"{result['goal_distance_m']:.3f} m"
            )
            exit_code = 0
    except (OperatorStopRequested, KeyboardInterrupt):
        trace["status"] = "interrupted"
        trace["reason"] = OPERATOR_STOP_REASON
        trace["operator_stop"] = stop_request.as_dict()
        print("[INTERRUPTED] final zero burst attempted; watchdog is 0.25 s")
        exit_code = 130
    except Exception as error:
        evidence = _exception_evidence(error)
        if stop_request.requested:
            # A native call may report an error after SIGINT/SIGTERM was
            # delivered but before the loop reaches its next checkpoint.  The
            # user's STOP remains the primary status; preserve the native
            # failure as secondary diagnostic evidence.
            trace["status"] = "interrupted"
            trace["reason"] = OPERATOR_STOP_REASON
            trace["operator_stop"] = stop_request.as_dict()
            trace["operator_stop_suppressed_exception"] = evidence
            print(
                "[INTERRUPTED] operator STOP retained; a concurrent native "
                f"error was recorded: {error}"
            )
            exit_code = 130
        else:
            trace["status"] = "aborted"
            trace["reason"] = str(error)
            trace["exception"] = evidence
            print(f"[ABORTED] {error}")
            exit_code = 3
    finally:
        if stop_request.requested and trace.get("status") not in {
            "interrupted",
            "aborted",
        }:
            trace["status"] = "interrupted"
            trace["reason"] = OPERATOR_STOP_REASON
            trace["operator_stop"] = stop_request.as_dict()
            exit_code = 130
        if source is not None:
            try:
                source.close()
            except Exception as error:
                _record_cleanup_error(trace, "navigation_source_close", error)
                if exit_code == 0 and not stop_request.requested:
                    trace["status"] = "aborted"
                    trace["reason"] = str(error)
                    trace["exception"] = _exception_evidence(error)
                    exit_code = 3
        # STOP can arrive while ROS/native source cleanup is in progress.  It
        # still owns the result unless a genuine abort was already primary.
        if stop_request.requested and trace.get("status") not in {
            "interrupted",
            "aborted",
        }:
            trace["status"] = "interrupted"
            trace["reason"] = OPERATOR_STOP_REASON
            trace["operator_stop"] = stop_request.as_dict()
            exit_code = 130
        for handled_signal, previous_handler in (
            (signal.SIGINT, previous_sigint),
            (signal.SIGTERM, previous_sigterm),
        ):
            try:
                signal.signal(handled_signal, previous_handler)
            except Exception as error:
                _record_cleanup_error(trace, "signal_handler_restore", error)
                if exit_code == 0 and not stop_request.requested:
                    trace["status"] = "aborted"
                    trace["reason"] = str(error)
                    trace["exception"] = _exception_evidence(error)
                    exit_code = 3
        trace["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            _write_trace(trace_path, trace)
            print(f"Trace: {trace_path}")
        except Exception as error:
            print(f"[TRACE ERROR] {error}")
            if exit_code == 0:
                exit_code = 3
    return exit_code


def _exit_controller_process(exit_code: int) -> None:
    """Exit after owned safety cleanup without Python native-module teardown.

    ``main()`` has already sent the final zero burst, closed the ROS source,
    restored signal handlers, and durably written the trace before this
    boundary is reached.  The Unitree SDK's CycloneDDS participant owns a
    native ``recvMC`` thread but exposes no shutdown API.  Letting CPython
    finalize that still-running participant has intermittently segfaulted
    *after* the trace was written, causing Qt to misreport an operator STOP as
    ``CrashExit, code=11``.  A process-level exit asks the kernel to terminate
    every remaining native thread together and avoids that unsafe destructor
    race.

    Flush explicitly because :func:`os._exit` intentionally skips Python's
    normal stream and ``atexit`` finalization.
    """

    try:
        sys.stdout.flush()
    finally:
        try:
            sys.stderr.flush()
        finally:
            os._exit(int(exit_code))


if __name__ == "__main__":
    _exit_controller_process(main())
