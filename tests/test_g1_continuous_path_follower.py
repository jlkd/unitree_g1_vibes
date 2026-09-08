import importlib
import json
import math
import struct
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


MODULE = "g1_continuous_path_follower"


def load_module():
    sys.modules.pop(MODULE, None)
    return importlib.import_module(MODULE)


def _disable_startup_observation_sweep(module, monkeypatch):
    """Keep unrelated controller fakes from needing simulated yaw motion."""

    monkeypatch.setattr(
        module,
        "G1_ACTIVE_LOCAL_RECOVERY_CONFIG",
        replace(
            module.G1_ACTIVE_LOCAL_RECOVERY_CONFIG,
            startup_observation_sweep_rad=0.0,
        ),
    )


def _allow_scripted_pose_teleports(module, monkeypatch):
    """Isolate legacy state-transition fixtures from real odometry validation.

    These fixtures jump directly to the endpoint to test a different boundary.
    Production discontinuity detection is covered with adjacent samples below.
    """

    monkeypatch.setattr(
        module.ActiveLocalRecoveryPlanner, "observe_execution_context",
        lambda self, **kwargs: None,
    )


def test_import_is_ros_and_sdk_side_effect_free():
    before = set(sys.modules)
    load_module()
    added = set(sys.modules) - before
    assert "rclpy" not in added
    assert not any(name.startswith("unitree_sdk2py") for name in added)


def test_controller_process_exit_flushes_then_skips_native_module_finalizers(
    monkeypatch,
):
    module = load_module()
    events = []

    class RecordingStream:
        def __init__(self, name):
            self.name = name

        def flush(self):
            events.append(f"flush:{self.name}")

    monkeypatch.setattr(module.sys, "stdout", RecordingStream("stdout"))
    monkeypatch.setattr(module.sys, "stderr", RecordingStream("stderr"))
    monkeypatch.setattr(module.os, "_exit", lambda code: events.append(("exit", code)))

    module._exit_controller_process(130)

    assert events == ["flush:stdout", "flush:stderr", ("exit", 130)]


def test_operator_stop_request_is_flag_only_until_safe_checkpoint():
    module = load_module()
    request = module.OperatorStopRequest()

    # This is exactly the operation performed by the POSIX signal handler: it
    # must return normally instead of raising asynchronously into native code.
    request.request(module.signal.SIGTERM)

    assert request.as_dict() == {
        "requested": True,
        "signal_number": module.signal.SIGTERM,
        "signal_name": "SIGTERM",
        "cooperative": True,
    }
    with pytest.raises(module.OperatorStopRequested, match="SIGINT/SIGTERM"):
        request.raise_if_requested()


@pytest.mark.parametrize("operator_stop", [False, True])
def test_main_records_full_native_traceback_and_operator_stop_keeps_precedence(
    tmp_path, monkeypatch, operator_stop
):
    module = load_module()
    plan = tmp_path / "direct.plan.json"
    plan.write_text(json.dumps(_direct_v1_document()), encoding="utf-8")

    class FakeSource:
        def __init__(self, _goal, **_kwargs):
            pass

        def close(self):
            if operator_stop:
                raise RuntimeError("native source cleanup conversion failed")

    class FakeClient:
        def SetTimeout(self, _value):
            pass

        def Init(self):
            pass

    class FakeLock:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_execute(*_args, stop_request, **_kwargs):
        if operator_stop:
            stop_request.request(module.signal.SIGTERM)
        raise TypeError("Unable to convert call argument to Python object")

    monkeypatch.setattr(module, "NavigationSource", FakeSource)
    monkeypatch.setattr(module, "execute_raw_guarded_reviewed_path", fake_execute)
    monkeypatch.setattr(module, "_configure_local_ros_environment", lambda: None)
    monkeypatch.setattr(module.base, "CommandOwnerLock", FakeLock)
    monkeypatch.setattr(module.base.planar, "validate_interface", lambda _value: None)
    monkeypatch.setattr(module.base.planar, "resolve_sdk_root", lambda _value: tmp_path)
    monkeypatch.setattr(
        module.base.planar,
        "load_sdk",
        lambda _value: {
            "origin": "fake-sdk",
            "ChannelFactoryInitialize": lambda *_args: None,
            "LocoClient": FakeClient,
        },
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))

    output = tmp_path / "controller-trace.json"
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "2.2",
            "--goal-y", "0.3", "--goal-yaw", "-0.2",
            "--direct-plan", str(plan), "--output", str(output), "--execute",
            "--feet-loaded", "--harness", "--clear-area", "--operator-ready",
            "--require-fused-obstacle-guard",
            "--confirmation", module.DIRECT_CONFIRMATION,
        ]
    )
    trace = json.loads(output.read_text(encoding="utf-8"))

    if operator_stop:
        assert result == 130
        assert trace["status"] == "interrupted"
        assert trace["reason"] == module.OPERATOR_STOP_REASON
        evidence = trace["operator_stop_suppressed_exception"]
        assert trace["operator_stop"]["signal_name"] == "SIGTERM"
        assert trace["cleanup_errors"][0]["phase"] == "navigation_source_close"
    else:
        assert result == 3
        assert trace["status"] == "aborted"
        evidence = trace["exception"]
        assert "operator_stop_suppressed_exception" not in trace
    assert evidence["type"] == "TypeError"
    assert evidence["message"] == "Unable to convert call argument to Python object"
    assert "fake_execute" in evidence["traceback"]
    assert "TypeError: Unable to convert call argument" in evidence["traceback"]


def test_live_raw_planner_and_guard_share_measured_g1_vertical_contract():
    module = load_module()
    footprint = module.G1_COLLISION_FOOTPRINT
    config = module.G1_RAW_CLOUD_DETOUR_CONFIG

    assert footprint.physical_body_height_m == pytest.approx(1.32)
    assert footprint.physical_body_width_m == pytest.approx(0.45)
    assert footprint.physical_body_fore_aft_depth_m == pytest.approx(0.20)
    assert config.floor_z_m == pytest.approx(footprint.floor_z_in_base_m)
    assert config.min_height_m == pytest.approx(
        footprint.ground_rejection_clearance_m
    )
    assert config.max_height_m == pytest.approx(footprint.physical_body_height_m)
    assert config.floor_z_m + config.min_height_m == pytest.approx(
        footprint.collision_min_z_in_base_m
    )
    assert config.floor_z_m + config.max_height_m == pytest.approx(
        footprint.physical_body_top_z_in_base_m
    )

    source = Path(module.__file__).read_text(encoding="utf-8")
    raw_call = source.index("raw_result = stable_raw_planner.plan(")
    raw_call_end = source.index(")", raw_call)
    raw_arguments = source[raw_call:raw_call_end]
    assert "footprint=G1_COLLISION_FOOTPRINT" in raw_arguments
    assert "planner_config=G1_RAW_CLOUD_DETOUR_CONFIG" in raw_arguments
    assert "self_return_exclusion=G1_SELF_RETURN_EXCLUSION" in raw_arguments


def test_live_compact_collision_profile_preserves_requested_clearances():
    module = load_module()
    footprint = module.G1_COLLISION_FOOTPRINT
    stop_model = module.G1_COLLISION_STOP_MODEL
    planner = module.G1_RAW_CLOUD_DETOUR_CONFIG

    assert footprint.physical_body_width_m == pytest.approx(0.45)
    assert module.G1_EFFECTIVE_HALF_WIDTH_M == pytest.approx(0.315)
    assert module.G1_EFFECTIVE_HALF_WIDTH_M == pytest.approx(
        footprint.static_half_width_m + stop_model.pose_lateral_margin_m
    )
    assert module.G1_PLANNED_PHYSICAL_SIDE_CLEARANCE_M == pytest.approx(0.10)
    assert module.G1_PLANNED_PHYSICAL_SIDE_CLEARANCE_M == pytest.approx(
        module.G1_EFFECTIVE_HALF_WIDTH_M
        - footprint.physical_half_width_m
        + planner.required_clearance_m
    )
    assert module.G1_MINIMUM_TWO_OBSTACLE_GAP_M == pytest.approx(0.65)
    assert module.G1_MINIMUM_TWO_OBSTACLE_GAP_M == pytest.approx(
        2.0 * (module.G1_EFFECTIVE_HALF_WIDTH_M + planner.required_clearance_m)
    )
    assert module.G1_OUTSIDE_TURN_PHYSICAL_CLEARANCE_M == pytest.approx(0.20)
    assert footprint.ground_rejection_clearance_m == pytest.approx(0.12)
    assert footprint.structural_low_min_height_m == pytest.approx(0.05578)
    assert planner.structural_low_min_height_m == pytest.approx(0.05578)
    recovery = module.G1_ACTIVE_LOCAL_RECOVERY_CONFIG
    rotation_physical_clearance = (
        math.hypot(
            module.G1_EFFECTIVE_HALF_LENGTH_M,
            module.G1_EFFECTIVE_HALF_WIDTH_M,
        )
        + recovery.rotation_required_clearance_m
        - footprint.physical_half_width_m
    )
    assert recovery.prefer_lateral_before_rotation is False
    assert recovery.enable_coupled_recovery_commands is True
    assert recovery.translation_yaw_gain == pytest.approx(0.60)
    assert recovery.rotation_required_clearance_m == pytest.approx(0.11)
    assert module.G1_COMMAND_REQUIRED_CLEARANCE_M == pytest.approx(0.01)
    assert module.G1_ROTATION_COMMAND_REQUIRED_CLEARANCE_M == pytest.approx(0.11)
    assert math.degrees(recovery.startup_observation_sweep_rad) == pytest.approx(12.0)
    assert recovery.blocked_front_shift_bonus > 0.0
    assert recovery.clear_front_heading_rotation_bonus > 0.0
    assert recovery.clear_front_lateral_penalty > 0.0
    assert recovery.route_commitment_max_lease_scale == pytest.approx(2.0)
    assert rotation_physical_clearance > 0.10
    assert module.G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.enable_persistent_points is True
    assert module.G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.evidence_horizon_s == pytest.approx(
        0.80
    )
    assert (
        module.G1_STABLE_RAW_CLOUD_DETOUR_CONFIG.minimum_persistent_observations
        == 2
    )
    assert module.G1_ALPHA_BETA_TRACK_CONFIG.alpha == pytest.approx(0.30)
    assert module.G1_ALPHA_BETA_TRACK_CONFIG.beta == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("clearance", "expected_scale"),
    [
        (0.20, 1.0),
        (0.05, 1.0),
        (0.03, 0.75),
        (0.01, 0.50),
    ],
)
def test_proximity_governor_tapers_speed_without_changing_direction_or_yaw(
    clearance, expected_scale
):
    module = load_module()

    velocity, evidence = module._apply_proximity_translation_taper(
        (0.16, -0.12, 0.18),
        {"nearest_clearance_m": clearance},
    )

    assert velocity == pytest.approx(
        (0.16 * expected_scale, -0.12 * expected_scale, 0.18)
    )
    assert evidence["scale"] == pytest.approx(expected_scale)
    assert evidence["clearance_contract_changed"] is False


def test_proximity_governor_does_not_modify_pure_rotation_or_missing_evidence():
    module = load_module()

    rotation, rotation_evidence = module._apply_proximity_translation_taper(
        (0.0, 0.0, 0.18), {"nearest_clearance_m": 0.011}
    )
    unknown, unknown_evidence = module._apply_proximity_translation_taper(
        (0.20, 0.0, 0.0), {"nearest_clearance_m": None}
    )

    assert rotation == pytest.approx((0.0, 0.0, 0.18))
    assert rotation_evidence["active"] is False
    assert unknown == pytest.approx((0.20, 0.0, 0.0))
    assert unknown_evidence["active"] is False


@pytest.mark.parametrize(
    ("primitive_name", "velocity", "expected"),
    [
        ("ROTATE_LEFT", (0.0, 0.0, 0.08), True),
        ("ROTATE_RIGHT", (0.0, 0.0, -0.08), True),
        ("ROTATE_LEFT", (0.0, 0.0, -0.08), False),
        ("ROTATE_RIGHT", (0.0, 0.0, 0.08), False),
        # A nonzero transition ramp is not evidence that the selected yaw
        # primitive executed, even when it includes angular velocity.
        ("ROTATE_LEFT", (0.03, 0.0, 0.08), False),
        ("ROTATE_RIGHT", (0.0, -0.03, -0.08), False),
        ("ROTATE_LEFT", (0.0, 0.0, 0.0), False),
        ("LATERAL_LEFT", (0.0, 0.0, 0.08), False),
    ],
)
def test_startup_sweep_rpc_ack_requires_matching_executed_pure_yaw(
    primitive_name, velocity, expected
):
    module = load_module()

    assert module._startup_sweep_rpc_matches_selected_primitive(
        primitive_name, velocity
    ) is expected


def test_startup_sweep_execution_ack_occurs_only_after_guarded_rpc_returns():
    module = load_module()
    source = Path(module.__file__).read_text(encoding="utf-8")
    execute_source = source.split(
        "def execute_raw_guarded_reviewed_path", 1
    )[1].split("def build_parser", 1)[0]

    rpc_at = execute_source.index("client.SetVelocity(*velocity")
    match_at = execute_source.index(
        "_startup_sweep_rpc_matches_selected_primitive(", rpc_at
    )
    record_at = execute_source.index(
        '"record_executed_startup_command"', match_at
    )
    assert rpc_at < match_at < record_at


def test_live_floor_band_rejects_trace_edge_noise_but_retains_taller_geometry():
    module = load_module()
    floor_z = module.G1_COLLISION_FOOTPRINT.floor_z_in_base_m
    trace_floor_noise = np.array(
        [[0.35, 0.128, floor_z + 0.10044]], dtype=float
    )
    taller_geometry = np.array([[0.35, 0.128, floor_z + 0.13]], dtype=float)

    clear = module.evaluate_swept_footprint(
        {"mid360": trace_floor_noise},
        vx_mps=0.20,
        omega_rad_s=0.0,
        footprint=module.G1_COLLISION_FOOTPRINT,
        stop_model=module.G1_COLLISION_STOP_MODEL,
        self_return_exclusion=module.G1_SELF_RETURN_EXCLUSION,
    )
    blocked = module.evaluate_swept_footprint(
        {"mid360": taller_geometry},
        vx_mps=0.20,
        omega_rad_s=0.0,
        footprint=module.G1_COLLISION_FOOTPRINT,
        stop_model=module.G1_COLLISION_STOP_MODEL,
        self_return_exclusion=module.G1_SELF_RETURN_EXCLUSION,
    )

    assert clear.state == "CLEAR"
    assert blocked.state == "BLOCKED"


def test_live_ground_cutoff_is_shared_by_raw_planner_and_command_guard():
    module = load_module()
    floor_z = module.G1_COLLISION_FOOTPRINT.floor_z_in_base_m
    below_cutoff = np.array([[0.32, 0.0, floor_z + 0.119]], dtype=float)
    above_cutoff = np.array([[0.32, 0.0, floor_z + 0.121]], dtype=float)
    planner_arguments = {
        "footprint": module.G1_COLLISION_FOOTPRINT,
        "stop_model": module.G1_COLLISION_STOP_MODEL,
        "self_return_exclusion": module.G1_SELF_RETURN_EXCLUSION,
        "config": module.G1_RAW_CLOUD_DETOUR_CONFIG,
    }

    below_plan = module.plan_raw_cloud_detour(
        {"mid360": below_cutoff.copy(), "rgbd": below_cutoff.copy()},
        (1.0, 0.0),
        **planner_arguments,
    )
    above_plan = module.plan_raw_cloud_detour(
        {"mid360": above_cutoff.copy(), "rgbd": above_cutoff.copy()},
        (1.0, 0.0),
        **planner_arguments,
    )

    assert below_plan.status == module.RAW_PATH_CLEAR_DIRECT
    assert below_plan.evidence["sources"]["mid360"][
        "height_valid_point_count"
    ] == 0
    assert above_plan.status != module.RAW_PATH_CLEAR_DIRECT
    assert above_plan.evidence["sources"]["mid360"][
        "collision_candidate_point_count"
    ] == 1
    assert next(
        candidate
        for candidate in above_plan.evidence["candidates"]
        if candidate["name"] == "DIRECT"
    )["clear"] is False

    guard_arguments = {
        "vx_mps": 0.20,
        "omega_rad_s": 0.0,
        "footprint": module.G1_COLLISION_FOOTPRINT,
        "stop_model": module.G1_COLLISION_STOP_MODEL,
        "self_return_exclusion": module.G1_SELF_RETURN_EXCLUSION,
    }
    below_guard = module.evaluate_swept_footprint(
        {"mid360": below_cutoff}, **guard_arguments
    )
    above_guard = module.evaluate_swept_footprint(
        {"mid360": above_cutoff}, **guard_arguments
    )

    assert below_guard.state == "CLEAR"
    assert above_guard.state == "BLOCKED"
    assert above_guard.blocking_point_base_xyz == pytest.approx(above_cutoff[0])


def test_live_leg_filter_removes_measured_self_return_but_not_adjacent_obstacle():
    module = load_module()
    measured_self_return = np.array(
        [
            [0.1856, 0.0464, -0.8404],
            [0.1604, 0.1155, -0.7052],
            [0.1745, 0.0413, -0.6720],
            [0.18545, 0.0372, -0.7277],
            [0.19137, 0.02279, -0.6985],
            [0.19894, 0.01997, -0.7033],
            [0.18213, 0.03978, -0.6577],
            [0.17439, 0.04982, -0.5804],
        ],
        dtype=float,
    )
    adjacent_external = np.array([[0.170, 0.030, -0.8404]], dtype=float)
    arguments = {
        "vx_mps": 0.0,
        "omega_rad_s": 0.0,
        "footprint": module.G1_COLLISION_FOOTPRINT,
        "stop_model": module.G1_COLLISION_STOP_MODEL,
        "self_return_exclusion": module.G1_SELF_RETURN_EXCLUSION,
    }

    self_decision = module.evaluate_swept_footprint(
        {"mid360": measured_self_return, "rgbd": measured_self_return},
        **arguments,
    )
    obstacle_decision = module.evaluate_swept_footprint(
        {"mid360": adjacent_external, "rgbd": adjacent_external},
        **arguments,
    )

    assert module.G1_SELF_RETURN_EXCLUSION.leg_radius_m == pytest.approx(0.10)
    assert self_decision.state == "CLEAR"
    assert obstacle_decision.state == "BLOCKED"


def test_live_middle_gap_proposal_threshold_brackets_exact_point_65_m():
    from g1_nav_dashboard import raw_cloud_detour

    module = load_module()
    required_width = module.G1_MINIMUM_TWO_OBSTACLE_GAP_M
    common_arguments = {
        "direct_blocking_point_indices": (0,),
        "route_forward": np.array([1.0, 0.0]),
        "route_left": np.array([0.0, 1.0]),
        "block_min_along_m": 1.0,
        "block_max_along_m": 1.0,
        "effective_half_width_m": module.G1_EFFECTIVE_HALF_WIDTH_M,
        "local_lateral_bound_m": 1.5,
        "config": module.G1_RAW_CLOUD_DETOUR_CONFIG,
    }

    def evaluate_gap(width_m):
        points = np.array(
            [[1.0, -0.10, -0.50], [1.0, -0.10 + width_m, -0.50]],
            dtype=float,
        )
        proposals, evidence = raw_cloud_detour._middle_gap_proposals(
            points, **common_arguments
        )
        return proposals, evidence["free_intervals"][0]

    below_proposals, below = evaluate_gap(required_width - 0.001)
    exact_proposals, exact = evaluate_gap(required_width)
    above_proposals, above = evaluate_gap(required_width + 0.001)

    assert required_width == pytest.approx(0.65)
    assert below["required_width_m"] == pytest.approx(0.65)
    assert below["raw_width_m"] == pytest.approx(0.649)
    assert below["candidate_eligible"] is False
    assert below_proposals == ()
    assert exact["required_width_m"] == pytest.approx(0.65)
    assert exact["raw_width_m"] == pytest.approx(0.65)
    assert exact["candidate_eligible"] is False
    assert exact_proposals == ()
    assert above["required_width_m"] == pytest.approx(0.65)
    assert above["raw_width_m"] == pytest.approx(0.651)
    assert above["candidate_eligible"] is True
    assert len(above_proposals) == 1


def test_live_planner_recovery_and_command_guard_share_one_stop_model():
    module = load_module()
    source = Path(module.__file__).read_text(encoding="utf-8")

    guard_call = source[source.index("decision = evaluate_swept_footprint(") :]
    guard_call = guard_call[: guard_call.index("\n        )")]
    planner_call = source[source.index("raw_result = stable_raw_planner.plan(") :]
    planner_call = planner_call[: planner_call.index("\n                    )")]
    recovery_call = source[
        source.index("recovery_decision = active_recovery_planner.plan(") :
    ]
    recovery_call = recovery_call[: recovery_call.index("\n                        )")]

    for call in (guard_call, planner_call, recovery_call):
        assert "stop_model=G1_COLLISION_STOP_MODEL" in call


def test_mission_request_accepts_finite_goal_without_session_envelope():
    module = load_module()
    start, goal, duration = module.validate_mission_request(
        (0.0, 0.0, 0.0), (125.0, -250.0, math.pi / 2), 90.0
    )
    assert start == (0.0, 0.0, 0.0)
    assert goal == (125.0, -250.0, math.pi / 2)
    assert duration == 90.0


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_mission_request_rejects_nonfinite_goal(invalid):
    module = load_module()
    with pytest.raises(ValueError, match="finite"):
        module.validate_mission_request((0.0, 0.0, 0.0), (invalid, 0.0, 0.0), 90.0)


def test_reviewed_path_geometry_has_no_session_envelope_and_checks_endpoints():
    module = load_module()
    assert module._validate_path_geometry(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 2.0, 0.0),
        ((0.0, 0.0), (1.0, 2.0)),
    ) is None
    assert module._validate_path_geometry(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        ((0.0, 0.0), (100.0, 100.0), (1.0, 0.0)),
    ) is None
    assert "endpoint" in module._validate_path_geometry(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        ((0.0, 0.0), (0.8, 0.0)),
    )


def test_full_visible_reviewed_route_terminalizes_normal_nav2_goal_snap():
    module = load_module()
    path = ((0.0, 0.0), (0.25, 0.0), (0.456, -0.082))
    goal = (0.472, -0.058, -0.17)

    terminalized, terminal = module._terminalize_visible_overlay(
        path, path, goal, route_terminal=True
    )
    assert terminal is True
    assert terminalized[:-1] == path[:-1]
    assert terminalized[-1] == goal[:2]

    prefix, prefix_terminal = module._terminalize_visible_overlay(
        path[:2], path, goal, route_terminal=True
    )
    assert prefix_terminal is False
    assert prefix == path[:2]

    staging, staging_terminal = module._terminalize_visible_overlay(
        path, path, goal, route_terminal=False
    )
    assert staging_terminal is False
    assert staging == path


def test_dry_run_creates_no_trace(tmp_path):
    module = load_module()
    output = tmp_path / "trace.json"
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0", "--mission-start-yaw", "0",
            "--goal-x", "0.5", "--goal-y", "0", "--goal-yaw", "0",
            "--output", str(output),
        ]
    )
    assert result == 0
    assert not output.exists()


def test_physical_execution_uses_reviewed_route_with_per_command_raw_guards():
    module = load_module()
    source = Path(module.__file__).read_text(encoding="utf-8")
    execute_source = source.split(
        "def execute_raw_guarded_reviewed_path", 1
    )[1].split(
        "def build_parser", 1
    )[0]
    main_source = source.split("def main", 1)[1]
    assert module.RAW_GUARDED_EXECUTION_RELEASED is True
    assert "_evaluate_compat_collision_snapshot(" in execute_source
    assert execute_source.index("_evaluate_compat_collision_snapshot(") < execute_source.index(
        "client.SetVelocity(*velocity"
    )
    assert '"local_prefix_runtime_gate": False' in execute_source
    assert "source.request_plan(" not in execute_source
    assert "execute_raw_guarded_reviewed_path(" in main_source


def test_raw_guarded_startup_wait_path_reports_reason_without_unbound_state(capsys):
    """Execute the failing startup branch, not merely inspect its source."""

    module = load_module()

    class AdvancingClock:
        def __init__(self):
            self.value = 0.0

        def __call__(self):
            self.value += 1.0
            return self.value

    class WaitingSource:
        path_points = ((0.0, 0.0), (0.5, 0.0))

        def poll(self, _timeout):
            return None

        def current_map_pose(self, _now):
            raise module.OdomAvailabilityRecheck("odometry not ready")

    with pytest.raises(
        module.SafetyAbort, match="initial raw-guard navigation gate timed out"
    ):
        module.execute_raw_guarded_reviewed_path(
            object(),
            WaitingSource(),
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            10.0,
            {"samples": []},
            monotonic=AdvancingClock(),
            sleep=lambda _duration: None,
        )

    output = capsys.readouterr().out
    assert "[MOTION WAIT]" in output
    assert "odometry not ready" in output


def test_operator_stop_after_control_poll_sends_final_zero_and_keeps_stop_primary(
    monkeypatch,
):
    module = load_module()
    stop_request = module.OperatorStopRequest()
    cleanup_calls = []

    class FakeSource:
        path_points = ((0.0, 0.0), (0.5, 0.0))
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False
        last_collision_points_base = {
            "mid360": np.array([[1.0, 1.0, 0.0]], dtype=float),
            "rgbd": np.array([[1.0, 1.0, 0.0]], dtype=float),
        }
        last_collision_snapshot_metadata = {}
        last_collision_guard = {"state": "CLEAR", "sources": {}}

        def __init__(self):
            self.poll_calls = 0

        def poll(self, _timeout):
            self.poll_calls += 1
            # First poll qualifies the stationary startup gate.  The second
            # occurs at the beginning of the 20 Hz command loop.
            if self.poll_calls == 2:
                stop_request.request(module.signal.SIGINT)

        def current_map_pose(self, _now):
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args, **_kwargs):
            return self.last_collision_guard

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, *command):
            self.commands.append(command)
            return 0

    def failing_zero_burst(*_args, **_kwargs):
        cleanup_calls.append("final_zero_burst")
        raise TypeError("native zero conversion failed")

    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.planar, "send_zero_burst", failing_zero_burst)

    client = FakeClient()
    trace = {"samples": [], "fsm_samples": []}
    with pytest.raises(module.OperatorStopRequested, match="SIGINT/SIGTERM"):
        module.execute_raw_guarded_reviewed_path(
            client,
            FakeSource(),
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            10.0,
            trace,
            stop_request=stop_request,
        )

    assert cleanup_calls == ["final_zero_burst"]
    assert client.commands == []
    assert trace["post_stop_samples"] == []
    assert trace["cleanup_errors"][0]["phase"] == "final_zero_burst"
    assert "native zero conversion failed" in trace["cleanup_errors"][0]["traceback"]


def test_execute_requires_reviewed_terminal_plan_even_if_release_latch_changes(
    tmp_path, monkeypatch
):
    module = load_module()
    output = tmp_path / "must-not-exist.json"
    monkeypatch.setattr(module, "RAW_GUARDED_EXECUTION_RELEASED", True)

    def unexpected_interface_validation(_interface):
        raise AssertionError("execution crossed into SDK/ROS setup")

    monkeypatch.setattr(
        module.base.planar, "validate_interface", unexpected_interface_validation
    )
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "0.5",
            "--goal-y", "0", "--goal-yaw", "0", "--output", str(output),
            "--execute", "--feet-loaded", "--harness", "--clear-area",
            "--operator-ready", "--require-fused-obstacle-guard",
            "--confirmation", module.CONFIRMATION,
        ]
    )

    assert result == 2
    assert not output.exists()


def test_ros_poll_drains_callbacks_with_a_bounded_budget(monkeypatch):
    module = load_module()
    assert module.CALLBACK_DRAIN_LIMIT == 64
    assert 0.0 < module.CALLBACK_DRAIN_BUDGET_SECONDS <= 0.01

    class FakeRclpy:
        def __init__(self):
            self.calls = []

        def spin_once(self, _node, *, timeout_sec):
            self.calls.append(timeout_sec)

    fake = FakeRclpy()
    source = module.NavigationSource.__new__(module.NavigationSource)
    source.rclpy = fake
    source.node = object()
    monkeypatch.setattr(module.time, "monotonic", lambda: 1.0)
    source.poll(0.025)

    assert len(fake.calls) == module.CALLBACK_DRAIN_LIMIT
    assert fake.calls[0] == 0.025
    assert all(value == 0.0 for value in fake.calls[1:])


def test_ros_poll_stops_when_callback_budget_expires(monkeypatch):
    module = load_module()

    class FakeRclpy:
        def __init__(self):
            self.calls = 0

        def spin_once(self, _node, *, timeout_sec):
            self.calls += 1

    moments = iter((0.0, 0.0, module.CALLBACK_DRAIN_BUDGET_SECONDS + 0.001))
    fake = FakeRclpy()
    source = module.NavigationSource.__new__(module.NavigationSource)
    source.rclpy = fake
    source.node = object()
    monkeypatch.setattr(module.time, "monotonic", lambda: next(moments))
    source.poll(0.0)

    assert fake.calls == 2


def test_direct_ros_poll_uses_background_executor_without_double_spinning():
    module = load_module()

    class FakeThread:
        def is_alive(self):
            return True

    class FakeStop:
        def __init__(self):
            self.waits = []

        def is_set(self):
            return False

        def wait(self, timeout):
            self.waits.append(timeout)

    class FakeRclpy:
        def spin_once(self, *_args, **_kwargs):
            raise AssertionError("background-owned node was spun twice")

    source = module.NavigationSource.__new__(module.NavigationSource)
    source.rclpy = FakeRclpy()
    source.node = object()
    source._callback_executor_thread = FakeThread()
    source._callback_executor_stop = FakeStop()
    source._callback_executor_error = None

    source.poll(0.025)

    assert source._callback_executor_stop.waits == [0.025]


def test_collision_cloud_history_is_bounded_and_keeps_recent_exact_stamps(
    monkeypatch,
):
    module = load_module()
    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.collision_clouds = {
        name: module.deque(maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH)
        for name in module.COLLISION_SOURCES
    }
    source.collision_last_stamp = {}
    source.collision_errors = {}
    moments = iter(float(index) for index in range(1, 7))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(moments))

    for stamp in range(1, 7):
        message = SimpleNamespace(
            header=SimpleNamespace(
                stamp=SimpleNamespace(sec=stamp, nanosec=0)
            )
        )
        source._collision_cloud_callback("mid360", message)

    history = source.collision_clouds["mid360"]
    assert len(history) == module.COLLISION_CLOUD_HISTORY_DEPTH
    assert [item[0].header.stamp.sec for item in history] == [3, 4, 5, 6]
    assert source.collision_errors == {}


def test_collision_callback_commits_stamp_error_and_history_atomically(monkeypatch):
    module = load_module()
    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.collision_clouds = {
        name: module.deque(maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH)
        for name in module.COLLISION_SOURCES
    }
    source.collision_last_stamp = {"mid360": 1_000_000_000}
    source.collision_errors = {"mid360": "previous incomplete sample"}
    old_message = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0))
    )
    new_message = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=0))
    )
    source.collision_clouds["mid360"].append((old_message, 1.0))
    callback_reached_lock = module.threading.Event()

    def callback_time():
        callback_reached_lock.set()
        return 2.0

    monkeypatch.setattr(module.time, "monotonic", callback_time)
    with source._sensor_state_lock:
        writer = module.threading.Thread(
            target=source._collision_cloud_callback,
            args=("mid360", new_message),
        )
        writer.start()
        assert callback_reached_lock.wait(timeout=0.25)
        assert source.collision_last_stamp["mid360"] == 1_000_000_000
        assert source.collision_errors["mid360"] == "previous incomplete sample"
        assert len(source.collision_clouds["mid360"]) == 1
    writer.join(timeout=0.25)

    assert not writer.is_alive()
    assert source.collision_last_stamp["mid360"] == 2_000_000_000
    assert "mid360" not in source.collision_errors
    assert len(source.collision_clouds["mid360"]) == 2


def _canonical_collision_cloud(module, frame, stamp_ns, *, fields=None):
    from sensor_msgs.msg import PointCloud2, PointField

    message = PointCloud2()
    message.header.frame_id = frame
    message.header.stamp.sec = stamp_ns // 1_000_000_000
    message.header.stamp.nanosec = stamp_ns % 1_000_000_000
    message.height = 1
    message.width = 1
    message.fields = (
        [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        if fields is None
        else fields
    )
    message.is_bigendian = False
    message.point_step = 12
    message.row_step = 12
    message.data = struct.pack("<fff", 5.0, 0.0, 0.5)
    return message


def _collision_endpoint(module, gid_byte=1, *, topic_type=None):
    return SimpleNamespace(
        topic_type=topic_type or module.COLLISION_CLOUD_TOPIC_TYPE,
        endpoint_gid=bytes([gid_byte] * 24),
    )


def _collision_source(
    module,
    *,
    now_s=10.05,
    stamp_ns=10_000_000_000,
    histories=None,
    endpoints=None,
    tf_buffer=None,
):
    class FakeClock:
        def now(self):
            return SimpleNamespace(nanoseconds=int(now_s * 1.0e9))

    class IdentityBuffer:
        def lookup_transform_full(self, *_args, **_kwargs):
            return SimpleNamespace(
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )

    endpoint_map = {
        config["topic"]: [_collision_endpoint(module, index + 1)]
        for index, config in enumerate(module.COLLISION_SOURCES.values())
    }
    if endpoints is not None:
        endpoint_map.update(endpoints)
    default_histories = {
        name: module.deque(
            ((_canonical_collision_cloud(module, config["frame"], stamp_ns), 10.0),),
            maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH,
        )
        for name, config in module.COLLISION_SOURCES.items()
    }
    if histories is not None:
        default_histories.update(histories)

    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.node = SimpleNamespace(
        get_publishers_info_by_topic=lambda topic: endpoint_map[topic],
        get_clock=lambda: FakeClock(),
    )
    source.tf_buffer = tf_buffer or IdentityBuffer()
    source.odom_tracker = SimpleNamespace(
        latest=SimpleNamespace(stamp_ns=stamp_ns)
    )
    source.collision_errors = {}
    source.collision_decoded = {}
    source.collision_publisher_identities = {}
    source.collision_clouds = default_histories
    source.last_collision_guard = {}
    source.last_collision_points_base = {}
    source.last_collision_snapshot_metadata = {}
    return source


def _assert_hard_collision_contract_failure(module, source, pattern):
    with pytest.raises(module.SafetyAbort, match=pattern) as captured:
        source.collision_guard(10.05, 0.1, 0.0, 0.0, 0.0)
    assert not isinstance(captured.value, module.CollisionGuardRecheck)
    assert source.last_collision_guard["state"] == "ERROR"
    assert source.last_collision_guard["condition_kind"] == "HARD_CONTRACT"
    assert source.last_collision_guard["recoverable"] is False


def test_collision_decode_does_not_hold_callback_state_lock(monkeypatch):
    module = load_module()
    old_stamp = 10_000_000_000
    new_stamp = 10_010_000_000
    source = _collision_source(module, stamp_ns=old_stamp)
    source.collision_last_stamp = {
        name: old_stamp for name in module.COLLISION_SOURCES
    }
    decode_started = module.threading.Event()
    release_decode = module.threading.Event()
    callback_finished = module.threading.Event()
    original_decode = module.decode_canonical_xyz
    first_decode = True

    def blocked_decode(*args, **kwargs):
        nonlocal first_decode
        if first_decode:
            first_decode = False
            decode_started.set()
            assert release_decode.wait(timeout=1.0)
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(module, "decode_canonical_xyz", blocked_decode)
    outcome = {}

    def acquire():
        try:
            outcome["snapshot"] = source.acquire_collision_snapshot(10.05)
        except BaseException as error:
            outcome["error"] = error

    reader = module.threading.Thread(target=acquire)
    reader.start()
    assert decode_started.wait(timeout=0.25)

    def publish_newer():
        source._collision_cloud_callback(
            "mid360",
            _canonical_collision_cloud(
                module, module.COLLISION_SOURCES["mid360"]["frame"], new_stamp
            ),
        )
        callback_finished.set()

    writer = module.threading.Thread(target=publish_newer)
    writer.start()
    # Decoding/TF work must not own the callback-state lock.
    assert callback_finished.wait(timeout=0.25)
    release_decode.set()
    writer.join(timeout=0.25)
    reader.join(timeout=1.0)

    assert "error" not in outcome
    assert not reader.is_alive()
    snapshot = outcome["snapshot"]
    assert all(
        metadata["stamp_ns"] == old_stamp
        for metadata in snapshot.source_metadata.values()
    )
    assert source.collision_last_stamp["mid360"] == new_stamp


def test_collision_guard_missing_sample_is_recoverable_availability_lapse():
    module = load_module()
    source = _collision_source(
        module,
        histories={
            "mid360": module.deque(
                maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH
            )
        },
    )

    with pytest.raises(module.CollisionGuardAvailabilityRecheck, match="waiting"):
        source.collision_guard(10.05, 0.1, 0.0, 0.0, 0.0)

    assert source.last_collision_guard["state"] == "UNKNOWN"
    assert (
        source.last_collision_guard["condition_kind"]
        == "TRANSIENT_AVAILABILITY"
    )
    assert source.last_collision_guard["recoverable"] is True


def test_collision_guard_exact_time_tf_lapse_is_recoverable():
    from tf2_ros import TransformException

    module = load_module()

    class FutureExtrapolationBuffer:
        def lookup_transform_full(self, *_args, **_kwargs):
            raise TransformException(
                "Lookup would require extrapolation into the future"
            )

    source = _collision_source(module, tf_buffer=FutureExtrapolationBuffer())

    with pytest.raises(
        module.CollisionGuardAvailabilityRecheck,
        match="no fresh exact-time transformable cloud",
    ):
        source.collision_guard(10.05, 0.1, 0.0, 0.0, 0.0)

    assert (
        source.last_collision_guard["condition_kind"]
        == "TRANSIENT_AVAILABILITY"
    )
    assert "extrapolation into the future" in source.last_collision_guard["reason"]


def test_collision_guard_zero_publishers_waits_before_first_identity_latch():
    module = load_module()
    topic = module.COLLISION_SOURCES["mid360"]["topic"]
    source = _collision_source(module, endpoints={topic: []})

    with pytest.raises(
        module.CollisionGuardAvailabilityRecheck, match="waiting to discover"
    ):
        source.collision_guard(10.05, 0.1, 0.0, 0.0, 0.0)
    assert source.last_collision_guard["publisher_count"] == 0
    assert source.last_collision_guard["condition_kind"] == "TRANSIENT_AVAILABILITY"


def test_collision_guard_zero_publishers_is_hard_after_identity_latch():
    module = load_module()
    topic = module.COLLISION_SOURCES["mid360"]["topic"]
    source = _collision_source(module, endpoints={topic: []})
    source.collision_publisher_identities["mid360"] = "01" * 24
    _assert_hard_collision_contract_failure(
        module, source, "must have exactly one publisher"
    )


def test_collision_guard_wrong_type_is_hard_contract_failure():
    module = load_module()
    topic = module.COLLISION_SOURCES["mid360"]["topic"]
    source = _collision_source(
        module,
        endpoints={
            topic: [
                _collision_endpoint(
                    module, topic_type="sensor_msgs/msg/LaserScan"
                )
            ]
        },
    )
    _assert_hard_collision_contract_failure(module, source, "publisher type")


def test_collision_guard_wrong_frame_is_hard_contract_failure():
    module = load_module()
    stamp_ns = 10_000_000_000
    wrong_frame = _canonical_collision_cloud(module, "map", stamp_ns)
    source = _collision_source(
        module,
        histories={
            "mid360": module.deque(
                ((wrong_frame, 10.0),),
                maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH,
            )
        },
    )
    _assert_hard_collision_contract_failure(module, source, "frame 'map'")


@pytest.mark.parametrize("malformation", ("header", "layout"))
def test_collision_guard_malformed_cloud_is_hard_contract_failure(malformation):
    module = load_module()
    if malformation == "header":
        malformed = SimpleNamespace()
        pattern = "header malformed"
    else:
        malformed = _canonical_collision_cloud(
            module,
            module.COLLISION_SOURCES["mid360"]["frame"],
            10_000_000_000,
            fields=[],
        )
        pattern = "decode failed"
    source = _collision_source(
        module,
        histories={
            "mid360": module.deque(
                ((malformed, 10.0),),
                maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH,
            )
        },
    )
    _assert_hard_collision_contract_failure(module, source, pattern)


def test_collision_guard_publisher_identity_change_is_hard_contract_failure():
    module = load_module()
    source = _collision_source(module)
    source.collision_publisher_identities["mid360"] = bytes([9] * 24).hex()
    _assert_hard_collision_contract_failure(
        module, source, "publisher identity changed"
    )


def test_collision_guard_uses_newest_fresh_exact_transformable_sample():
    from sensor_msgs.msg import PointCloud2, PointField
    from tf2_ros import TransformException

    module = load_module()

    def cloud(frame, stamp_ns):
        message = PointCloud2()
        message.header.frame_id = frame
        message.header.stamp.sec = stamp_ns // 1_000_000_000
        message.header.stamp.nanosec = stamp_ns % 1_000_000_000
        message.height = 1
        message.width = 1
        message.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        message.is_bigendian = False
        message.point_step = 12
        message.row_step = 12
        message.data = struct.pack("<fff", 5.0, 0.0, 0.5)
        return message

    older_stamp = 10_900_000_000
    latest_stamp = 11_000_000_000

    class FakeBuffer:
        def lookup_transform_full(
            self, _target, _target_time, _source, source_time, _fixed, **_kwargs
        ):
            if source_time.nanoseconds == latest_stamp:
                raise TransformException("newest source stamp awaits future TF")
            return SimpleNamespace(
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )

    class FakeClock:
        def now(self):
            return SimpleNamespace(nanoseconds=11_050_000_000)

    endpoint = SimpleNamespace(
        topic_type=module.COLLISION_CLOUD_TOPIC_TYPE,
        endpoint_gid=bytes([1] * 24),
    )
    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.node = SimpleNamespace(
        get_publishers_info_by_topic=lambda _topic: [endpoint],
        get_clock=lambda: FakeClock(),
    )
    source.tf_buffer = FakeBuffer()
    source.odom_tracker = SimpleNamespace(
        latest=SimpleNamespace(stamp_ns=latest_stamp)
    )
    source.collision_errors = {}
    source.collision_decoded = {}
    source.last_collision_guard = {}
    source.collision_clouds = {
        name: module.deque(
            (
                (cloud(config["frame"], older_stamp), 99.90),
                (cloud(config["frame"], latest_stamp), 99.99),
            ),
            maxlen=module.COLLISION_CLOUD_HISTORY_DEPTH,
        )
        for name, config in module.COLLISION_SOURCES.items()
    }

    decision = source.collision_guard(100.0, 0.1, 0.0, 0.0, 0.0)

    assert decision["state"] == "CLEAR"
    for metadata in decision["sources"].values():
        assert metadata["stamp_ns"] == older_stamp
        assert metadata["latest_stamp_ns"] == latest_stamp
        assert metadata["exact_join_lag_s"] == pytest.approx(0.1)


def test_local_grid_join_keeps_previous_exact_grid_during_new_tf_race():
    from tf2_ros import TransformException

    module = load_module()
    older_stamp = 10_900_000_000
    latest_stamp = 11_000_000_000
    older = SimpleNamespace(stamp_ns=older_stamp, observed_at_s=99.90)
    latest = SimpleNamespace(stamp_ns=latest_stamp, observed_at_s=99.99)

    class FakeBuffer:
        def __init__(self):
            self.requests = []

        def lookup_transform(self, target, source, requested, **kwargs):
            self.requests.append(
                (target, source, requested.nanoseconds, kwargs["timeout"])
            )
            if (
                target == module.ODOM_FRAME
                and source == module.BASE_FRAME
                and requested.nanoseconds == latest_stamp
            ):
                raise TransformException("new grid awaits future base TF")
            return SimpleNamespace(pose=(0.0, 0.0, 0.0))

    class FakeClock:
        def now(self):
            return SimpleNamespace(nanoseconds=11_050_000_000)

    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.local_grid_snapshot = latest
    source.local_grid_history = module.deque(
        (older, latest), maxlen=module.LOCAL_GRID_HISTORY_DEPTH
    )
    source.local_grid_error = ""
    source.node = SimpleNamespace(
        get_publishers_info_by_topic=lambda _topic: [object()],
        get_clock=lambda: FakeClock(),
    )
    source.tf_buffer = FakeBuffer()
    source._transform_snapshot_from_message = (
        lambda message, **_kwargs: message
    )
    source.latest_odom_snapshot = SimpleNamespace(
        observed_at_s=99.99,
        measured_motion_speed_mps=0.0,
        longitudinal_uncertainty_m=0.01,
    )

    evidence = source.local_motion_evidence(100.0)

    assert evidence.snapshot is older
    assert evidence.map_from_odom == (0.0, 0.0, 0.0)
    assert evidence.robot_pose_odom == (0.0, 0.0, 0.0)
    assert any(request[2] == latest_stamp for request in source.tf_buffer.requests)
    assert any(request[2] == older_stamp for request in source.tf_buffer.requests)


def test_feedback_qos_uses_latest_sample_and_held_tf_is_not_expired():
    module = load_module()
    source = open(module.__file__, encoding="utf-8").read()
    assert "depth=1" in source
    assert "TF_STALE_SECONDS" not in source
    assert module.READY_STALE_SECONDS == 0.75


def test_odometry_receipt_and_header_latency_have_separate_bounds():
    module = load_module()
    assert module.RAW_INITIAL_READY_TIMEOUT_SECONDS == pytest.approx(35.0)
    assert module.ODOM_RECEIVE_STALE_SECONDS == pytest.approx(0.20)
    assert module.ODOM_HEADER_STALE_SECONDS == pytest.approx(0.30)
    assert module.ODOM_HEADER_STALE_SECONDS > module.ODOM_RECEIVE_STALE_SECONDS
    assert module.ODOM_QUALIFY_RECEIVE_SECONDS == pytest.approx(0.15)
    assert module.ODOM_QUALIFY_HEADER_SECONDS == pytest.approx(0.25)
    assert module.ODOM_QUALIFY_SAMPLE_COUNT == 4
    assert module.ODOM_QUALIFY_SPAN_SECONDS == pytest.approx(0.25)
    assert module.ODOM_NO_ADVANCE_ABORT_SECONDS == pytest.approx(3.0)
    assert module.ODOM_REACQUIRE_ABORT_SECONDS == pytest.approx(10.0)


def _odom_observation(sequence, stamp_s, *, now_s=None, receive_age=0.01, header_age=0.05):
    if now_s is None:
        now_s = stamp_s + header_age
    return {
        "odom_sequence": int(sequence),
        "odom_stamp_ns": int(round(stamp_s * 1.0e9)),
        "odom_received_at_s": float(now_s) - float(receive_age),
        "odom_age_s": float(receive_age),
        "odom_header_age_s": float(header_age),
    }


def test_odom_qualification_requires_four_distinct_fresh_samples_over_quarter_second():
    module = load_module()
    window = module.OdomQualificationWindow()

    assert not window.observe(_odom_observation(1, 10.0))
    assert not window.observe(_odom_observation(2, 10.1))
    assert not window.observe(_odom_observation(3, 10.2))
    assert window.observe(_odom_observation(4, 10.3))
    assert window.qualified
    assert window.span_s == pytest.approx(0.3)

    # Re-reading one callback cannot manufacture additional qualification.
    window.reset()
    repeated = _odom_observation(5, 11.0)
    assert not window.observe(repeated)
    assert not window.observe(repeated)
    assert window.sample_count == 1

    # A sample outside the strict resume window discards prior progress.
    assert not window.observe(_odom_observation(6, 11.1, receive_age=0.16))
    assert window.sample_count == 0


def test_odom_reacquire_aborts_on_no_advance_and_on_unstable_total_window():
    module = load_module()
    state = module.OdomReacquireState()
    first = _odom_observation(10, 20.0, now_s=20.2, receive_age=0.2)
    state.enter(20.2, first)
    assert state.as_dict(20.2)["no_advance_elapsed_s"] == pytest.approx(0.0)
    assert state.abort_reason(23.2) is None
    assert "did not advance" in state.abort_reason(23.21)

    # Advancing callbacks prevent the silence abort, but an unavailable map TF
    # still cannot keep a mission alive forever without stable pose recovery.
    state = module.OdomReacquireState()
    state.enter(30.0, _odom_observation(1, 29.9, now_s=30.0))
    for index in range(2, 102):
        now = 30.0 + (index - 1) * 0.1
        state.enter(
            now,
            _odom_observation(index, now - 0.05, now_s=now),
            reset_window=True,
        )
    assert "stable fresh sample window" in state.abort_reason(40.01)


def _odom_endpoint(module, octet, *, topic_type=None):
    return SimpleNamespace(
        topic_type=topic_type or module.ODOM_TOPIC_TYPE,
        endpoint_gid=bytes([octet] * 24),
    )


def _odom_contract_source(module, endpoints):
    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.node = SimpleNamespace(
        get_publishers_info_by_topic=lambda _topic: list(endpoints)
    )
    source.odom_publisher_identity = None
    return source


def test_normalized_odom_zero_writers_before_latch_is_recoverable_then_latches():
    module = load_module()
    endpoints = []
    source = _odom_contract_source(module, endpoints)

    with pytest.raises(module.OdomAvailabilityRecheck, match="no discovered publisher") as missing:
        source._qualify_odom_publisher(now=10.0)
    assert missing.value.diagnostics["odom_publisher_count"] == 0
    assert (
        missing.value.diagnostics["odom_publisher_graph_state"]
        == "NO_PUBLISHER_DISCOVERED"
    )
    assert source.odom_publisher_identity is None

    endpoints.append(_odom_endpoint(module, 3))
    accepted = source._qualify_odom_publisher(now=10.1)
    assert accepted == bytes([3] * 24).hex()
    assert source.odom_publisher_identity == accepted


def test_normalized_odom_latched_writer_survives_zero_writer_rediscovery_gap():
    module = load_module()
    endpoint_a = _odom_endpoint(module, 3)
    endpoints = [endpoint_a]
    source = _odom_contract_source(module, endpoints)

    accepted = source._qualify_odom_publisher(now=20.0)
    endpoints.clear()
    with pytest.raises(module.OdomAvailabilityRecheck, match="DDS rediscovery") as missing:
        source._qualify_odom_publisher(now=20.1)
    assert missing.value.diagnostics["odom_publisher_gid"] == accepted
    assert source.odom_publisher_identity == accepted

    endpoints.append(endpoint_a)
    assert source._qualify_odom_publisher(now=20.2) == accepted


def test_normalized_odom_writer_change_across_zero_writer_gap_is_hard_failure():
    module = load_module()
    endpoints = [_odom_endpoint(module, 3)]
    source = _odom_contract_source(module, endpoints)

    source._qualify_odom_publisher(now=30.0)
    endpoints.clear()
    with pytest.raises(module.OdomAvailabilityRecheck):
        source._qualify_odom_publisher(now=30.1)

    endpoints.append(_odom_endpoint(module, 4))
    with pytest.raises(module.SafetyAbort, match="identity changed"):
        source._qualify_odom_publisher(now=30.2)


@pytest.mark.parametrize(
    ("endpoints", "message"),
    [
        ("duplicate", "must have exactly one publisher"),
        ("wrong_type", "publisher type"),
        ("zero_gid", "no valid endpoint GID"),
    ],
)
def test_normalized_odom_malformed_writer_graph_is_hard_failure(endpoints, message):
    module = load_module()
    endpoint_sets = {
        "duplicate": [_odom_endpoint(module, 3), _odom_endpoint(module, 4)],
        "wrong_type": [
            _odom_endpoint(
                module,
                3,
                topic_type="geometry_msgs/msg/PoseStamped",
            )
        ],
        "zero_gid": [_odom_endpoint(module, 0)],
    }
    source = _odom_contract_source(module, endpoint_sets[endpoints])

    with pytest.raises(module.SafetyAbort, match=message):
        source._qualify_odom_publisher(now=40.0)


def test_normalized_odom_writer_contract_is_hard_and_identity_latched():
    module = load_module()
    endpoints = [_odom_endpoint(module, 3)]
    source = _odom_contract_source(module, endpoints)

    accepted = source._qualify_odom_publisher()
    assert accepted == bytes([3] * 24).hex()
    assert source._qualify_odom_publisher() == accepted

    endpoints[0] = _odom_endpoint(module, 4)
    with pytest.raises(module.SafetyAbort, match="identity changed"):
        source._qualify_odom_publisher()

    source.odom_publisher_identity = None
    endpoints[0] = _odom_endpoint(
        module,
        3,
        topic_type="geometry_msgs/msg/PoseStamped",
    )
    with pytest.raises(module.SafetyAbort, match="publisher type"):
        source._qualify_odom_publisher()


def test_current_map_pose_classifies_zero_odom_writers_as_recoverable():
    module = load_module()
    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.node = SimpleNamespace(get_publishers_info_by_topic=lambda _topic: [])
    source.odom_publisher_identity = None
    source.odom_tracker = SimpleNamespace(fatal_error=None, latest=None)

    with pytest.raises(module.OdomAvailabilityRecheck, match="no discovered publisher") as missing:
        source.current_map_pose(50.0)
    assert missing.value.diagnostics["odom_publisher_count"] == 0
    assert (
        missing.value.diagnostics["odom_publisher_graph_state"]
        == "NO_PUBLISHER_DISCOVERED"
    )


def test_current_map_pose_classifies_stale_odom_and_missing_map_tf_as_recoverable():
    from tf2_ros import TransformException

    module = load_module()
    endpoint = SimpleNamespace(
        topic_type=module.ODOM_TOPIC_TYPE,
        endpoint_gid=bytes([5] * 24),
    )

    class Clock:
        def now(self):
            return SimpleNamespace(nanoseconds=10_000_000_000)

    source = module.NavigationSource.__new__(module.NavigationSource)
    source._sensor_state_lock = module.threading.RLock()
    source.node = SimpleNamespace(
        get_publishers_info_by_topic=lambda _topic: [endpoint],
        get_clock=lambda: Clock(),
    )
    source.odom_publisher_identity = None
    source.odom_tracker = SimpleNamespace(
        fatal_error=None,
        latest=SimpleNamespace(
            x=0.0,
            y=0.0,
            yaw=0.0,
            stamp_ns=9_900_000_000,
            received_at=9.79,
            sequence=7,
        ),
    )

    with pytest.raises(module.OdomAvailabilityRecheck, match="reception paused") as stale:
        source.current_map_pose(10.0)
    assert stale.value.diagnostics["odom_sequence"] == 7
    assert stale.value.diagnostics["odom_age_s"] == pytest.approx(0.21)

    source.odom_tracker.latest.received_at = 9.99

    class MissingTf:
        def lookup_transform(self, *_args, **_kwargs):
            raise TransformException("map transform awaits one callback")

    source.tf_buffer = MissingTf()
    with pytest.raises(module.OdomAvailabilityRecheck, match="temporarily unavailable"):
        source.current_map_pose(10.0)


def _reviewed_v2_document(
    module,
    *,
    terminal=True,
    final_target=None,
    route_endpoint=(0.5, 0.1, 0.2),
):
    from g1_nav_dashboard.reviewed_plan_v2 import (
        ReviewedCostmapEvidence,
        ReviewedPlanEvidence,
        reviewed_plan_document,
    )

    if final_target is None:
        final_target = (0.5, 0.1, 0.2) if terminal else (0.8, 0.1, 0.2)
    points = ((0.0, 0.0), (0.25, 0.05), (0.5, 0.1))
    evidence = ReviewedPlanEvidence(
        mission_start=(0.0, 0.0, 0.0),
        final_target=tuple(final_target),
        route_endpoint=tuple(route_endpoint),
        route_terminal=terminal,
        route_mode="exact" if terminal else "staging",
        review_request_generation=3,
        target_generation=4,
        route_generation=5,
        planned_from=(0.0, 0.0, 0.0),
        path_request_generation=6,
        path_request_stamp_ns=100,
        path_stamp_ns=200,
        path_source="action_result",
        points=points,
        points_digest_sha256=module._reviewed_points_digest(points),
        global_costmap=ReviewedCostmapEvidence(
            stamp_ns=50,
            frame_id="map",
            width=2,
            height=2,
            resolution=0.05,
            origin_x=-1.0,
            origin_y=-2.0,
            origin_yaw=0.0,
            cell_count=4,
            fingerprint_sha256="a" * 64,
        ),
    )
    return reviewed_plan_document(evidence)


def _direct_v1_document(
    *,
    mission_start=(0.0, 0.0, 0.0),
    planned_from=(0.6, -0.4, 0.1),
    final_target=(2.2, 0.3, -0.2),
):
    from g1_nav_dashboard.direct_route_v1 import (
        build_direct_route_evidence,
        direct_route_document,
    )

    evidence = build_direct_route_evidence(
        mission_start=mission_start,
        planned_from=planned_from,
        final_target=final_target,
        request_generation=7,
        target_generation=8,
        route_generation=9,
    )
    return direct_route_document(evidence)


def test_direct_plan_is_costmap_independent_and_accepts_far_finite_goal(tmp_path):
    module = load_module()
    plan = tmp_path / "direct.plan.json"
    document = _direct_v1_document()
    plan.write_text(json.dumps(document), encoding="utf-8")

    direct = module.load_direct_plan(
        str(plan), (0.0, 0.0, 0.0), (2.2, 0.3, -0.2)
    )
    assert direct.terminal is True
    assert direct.route_endpoint == (2.2, 0.3, -0.2)
    assert direct.points[0] == (0.6, -0.4)
    assert direct.points[-1] == (2.2, 0.3)
    start, goal, _ = module.validate_direct_mission_request(
        (0.0, 0.0, 0.0), direct.planned_from, direct.final_target, 90.0
    )
    assert start == (0.0, 0.0, 0.0)
    assert goal == (2.2, 0.3, -0.2)
    assert module._validate_direct_path_geometry(
        direct.planned_from, direct.final_target, direct.points
    ) is None

    far_start, far_goal, far_duration = module.validate_direct_mission_request(
        (0.0, 0.0, 0.0),
        (10.0, 10.0, 0.0),
        (1012.51, -750.0, math.pi),
        90.0,
    )
    assert far_start == (0.0, 0.0, 0.0)
    assert far_goal == (1012.51, -750.0, math.pi)
    assert far_duration == 90.0


def test_direct_physical_execution_skips_nav2_and_reaches_exact_final(
    tmp_path, monkeypatch
):
    module = load_module()
    plan = tmp_path / "direct.plan.json"
    plan.write_text(json.dumps(_direct_v1_document()), encoding="utf-8")
    captured = {}

    class FakeSource:
        def __init__(self, goal, **kwargs):
            captured["source_goal"] = goal
            captured["source_kwargs"] = kwargs

        def close(self):
            captured["source_closed"] = True

    class FakeClient:
        def SetTimeout(self, value):
            captured["timeout"] = value

        def Init(self):
            captured["client_initialized"] = True

    class FakeLock:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_execute(_client, _source, start, goal, _duration, trace, **options):
        captured["execution_start"] = start
        captured["execution_goal"] = goal
        captured["execution_options"] = options
        captured["authority"] = trace["route_authority"]
        return {
            "status": "success",
            "reason": "direct final target reached",
            "goal_distance_m": 0.01,
        }

    monkeypatch.setattr(module, "NavigationSource", FakeSource)
    monkeypatch.setattr(module, "execute_raw_guarded_reviewed_path", fake_execute)
    monkeypatch.setattr(module, "_configure_local_ros_environment", lambda: None)
    monkeypatch.setattr(module.base, "CommandOwnerLock", FakeLock)
    monkeypatch.setattr(module.base.planar, "validate_interface", lambda _value: None)
    monkeypatch.setattr(module.base.planar, "resolve_sdk_root", lambda _value: tmp_path)
    monkeypatch.setattr(
        module.base.planar,
        "load_sdk",
        lambda _value: {
            "origin": "fake-sdk",
            "ChannelFactoryInitialize": lambda *_args: None,
            "LocoClient": FakeClient,
        },
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))

    output = tmp_path / "direct-trace.json"
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "2.2",
            "--goal-y", "0.3", "--goal-yaw", "-0.2",
            "--direct-plan", str(plan), "--output", str(output), "--execute",
            "--feet-loaded", "--harness", "--clear-area", "--operator-ready",
            "--require-fused-obstacle-guard",
            "--confirmation", module.DIRECT_CONFIRMATION,
        ]
    )

    assert result == 0
    assert captured["source_goal"] == (2.2, 0.3, -0.2)
    assert captured["source_kwargs"]["enable_nav2_features"] is False
    assert captured["execution_goal"] == (2.2, 0.3, -0.2)
    stop_request = captured["execution_options"].pop("stop_request")
    assert isinstance(stop_request, module.OperatorStopRequest)
    assert stop_request.requested is False
    assert captured["execution_options"] == {
        "route_terminal": True,
        "direct_route": True,
    }
    assert captured["authority"] == {
        "kind": "operator_direct",
        "planner_used": False,
        "costmap_used": False,
    }
    trace = json.loads(output.read_text(encoding="utf-8"))
    assert trace["status"] == "success"
    assert trace["policy"]["planner_used"] is False
    assert trace["policy"]["costmap_used"] is False
    assert trace["policy"]["raw_detour_side_latching"] is True
    assert trace["policy"]["raw_blocked_debounce_enabled"] is False
    assert trace["policy"]["raw_obstacle_persistence_horizon_s"] == pytest.approx(
        0.80
    )
    assert trace["policy"]["raw_obstacle_minimum_persistent_observations"] == 2
    assert trace["policy"]["raw_point_cloud_accumulation_enabled"] is True
    assert trace["policy"]["obstacle_track_memory"] == {
        "enabled": True,
        "authority": "shadow_only_no_motion_authority",
        "stores_raw_points": False,
        "update_trigger": "completed_unique_raw_planning_sensor_generation",
        "deduplication_key": "raw_source_gid_and_stamp_pair",
        "cluster_source": "exact_snapshot_before_temporal_persistence",
        "alpha": pytest.approx(0.30),
        "beta": pytest.approx(0.05),
        "config": module.asdict(module.G1_ALPHA_BETA_TRACK_CONFIG),
        "static_enter_speed_mps": pytest.approx(0.04),
        "moving_enter_speed_mps": pytest.approx(0.10),
    }
    assert trace["obstacle_track_observations"] == []
    assert trace["obstacle_track_memory_summary"] == {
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
    assert trace["direct_initial_plan"]["route_endpoint"] == {
        "x": 2.2,
        "y": 0.3,
        "yaw": -0.2,
    }
    assert "reviewed_initial_plan" not in trace


def test_trace_records_exact_motion_source_provenance():
    module = load_module()
    args = module.build_parser().parse_args(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "1", "--goal-y", "0",
            "--goal-yaw", "0", "--direct-plan", "/tmp/direct.plan.json",
        ]
    )

    trace = module._new_trace(args, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 10.0)
    provenance = trace["software_provenance"]

    assert provenance["authority"] == "diagnostic_only_no_motion_authority"
    assert set(provenance["components"]) == {
        "g1_continuous_path_follower",
        "active_local_recovery",
        "continuous_tracking",
        "raw_prefix_continuation",
        "stable_raw_cloud_detour",
        "raw_cloud_detour",
        "local_collision_geometry",
        "obstacle_track_memory",
    }
    for record in provenance["components"].values():
        assert Path(record["path"]).is_file()
        assert len(record["sha256"]) == 64
        assert record["size_bytes"] > 0
        assert record["read_error"] is None


def test_async_raw_worker_is_single_outstanding_and_nonblocking():
    module = load_module()

    class SlowStablePlanner:
        def plan(self, *_args, **_kwargs):
            module.time.sleep(0.05)
            evidence = {
                "classification": module.RAW_PATH_CLEAR_DIRECT,
                "selected_candidate_name": "DIRECT",
                "terminal_local_path": True,
            }
            return module.RawCloudDetourResult(
                status=module.RAW_PATH_CLEAR_DIRECT,
                reason="test clear",
                selected_side=None,
                waypoints_base_xy=((0.0, 0.0), (1.0, 0.0)),
                path_base_xy=((0.0, 0.0), (1.0, 0.0)),
                clusters=(),
                evidence=evidence,
                evidence_digest="a" * 64,
            )

    class RecoveryPlanner:
        startup_observation_sweep_complete = True

        def plan(self, *_args, **_kwargs):
            raise AssertionError("clear route must not invoke recovery")

    mutable_points = _two_raw_sources()
    snapshot = module._freeze_collision_snapshot_for_planning(
        module.QualifiedCollisionSnapshot(
            acquired_at_s=1.0,
            odom_stamp_ns=1,
            points_by_source=mutable_points,
            source_metadata={},
            identity="async-test",
        )
    )
    request = module.AsyncRawPlanningRequest(
        sequence=1,
        control_epoch=0,
        submitted_at_s=1.0,
        observation_time_s=1.0,
        snapshot=snapshot,
        pose_map=(0.0, 0.0, 0.0),
        goal_base_xy=(1.0, 0.0),
        previous_command=(0.0, 0.0, 0.0),
        previous_mode="track",
        planner_previous_command=(0.0, 0.0, 0.0),
        planner_previous_mode="track",
        stopped_start_probe=False,
        recovery_command_context=False,
        recovery_lease_active=False,
        startup_sweep_pending=False,
        committed_prefix_status=None,
        state_signature=("stable",),
        route_identity="route",
    )

    worker = module.AsyncRawPlanningWorker()
    try:
        started = module.time.perf_counter()
        worker.submit(request, SlowStablePlanner(), RecoveryPlanner())
        assert module.time.perf_counter() - started < 0.04
        assert worker.pending is True
        assert worker.take_ready() is None
        with pytest.raises(RuntimeError, match="already outstanding"):
            worker.submit(request, SlowStablePlanner(), RecoveryPlanner())
        deadline = module.time.monotonic() + 1.0
        result = None
        while result is None and module.time.monotonic() < deadline:
            module.time.sleep(0.005)
            result = worker.take_ready()
        assert result is not None
        assert result.raw_result.status == module.RAW_PATH_CLEAR_DIRECT
        assert result.recovery_decision is None
        assert worker.pending is False
    finally:
        worker.close()

    with pytest.raises(ValueError, match="read-only"):
        snapshot.points_by_source["mid360"][0, 0] = 9.0


def test_async_route_entry_recovery_preserves_detour_side_guidance():
    module = load_module()
    raw = module.RawCloudDetourResult(
        status=module.RAW_PATH_DETOUR,
        reason="left entry needs bounded reorientation",
        selected_side="LEFT",
        waypoints_base_xy=((0.0, 0.0), (0.0, 0.8), (1.0, 0.8)),
        path_base_xy=((0.0, 0.0), (0.0, 0.8), (1.0, 0.8)),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_DETOUR,
            "selected_candidate_name": "LEFT",
            "terminal_local_path": False,
        },
        evidence_digest="a" * 64,
    )

    class StablePlanner:
        last_current_snapshot_clusters = ()

        def plan(self, *_args, **_kwargs):
            return raw

    class RecoveryPlanner:
        startup_observation_sweep_complete = True

        def __init__(self):
            self.kwargs = None

        def plan(self, *_args, **kwargs):
            self.kwargs = kwargs
            return object()

    snapshot = module._freeze_collision_snapshot_for_planning(
        module.QualifiedCollisionSnapshot(
            acquired_at_s=1.0,
            odom_stamp_ns=1,
            points_by_source=_two_raw_sources(),
            source_metadata={},
            identity="route-entry",
        )
    )
    request = module.AsyncRawPlanningRequest(
        sequence=1,
        control_epoch=0,
        submitted_at_s=1.0,
        observation_time_s=1.0,
        snapshot=snapshot,
        pose_map=(0.0, 0.0, 0.0),
        goal_base_xy=(2.0, 0.0),
        previous_command=(0.0, 0.0, 0.0),
        previous_mode="track",
        planner_previous_command=(0.0, 0.0, 0.0),
        planner_previous_mode="track",
        stopped_start_probe=False,
        recovery_command_context=False,
        recovery_lease_active=False,
        startup_sweep_pending=False,
        committed_prefix_status=None,
        state_signature=("entry",),
        route_identity="route-entry",
    )
    recovery = RecoveryPlanner()

    result = module._compute_async_raw_plan(request, StablePlanner(), recovery)

    assert result.route_entry_requires_bounded_reorientation is True
    assert recovery.kwargs["nominal_result"] is raw
    assert recovery.kwargs["preferred_side"] == "LEFT"


def test_async_snapshot_reuses_only_owned_read_only_live_arrays():
    module = load_module()
    live_points = np.array([[0.5, 0.0, 0.4]], dtype=np.float64)
    live_points.setflags(write=False)
    writable_points = np.array([[0.7, 0.1, 0.5]], dtype=np.float64)
    frozen = module._freeze_collision_snapshot_for_planning(
        module.QualifiedCollisionSnapshot(
            acquired_at_s=1.0,
            odom_stamp_ns=1,
            points_by_source={
                "mid360": live_points,
                "rgbd": writable_points,
            },
            source_metadata={},
            identity="copy-contract",
        )
    )

    assert frozen.points_by_source["mid360"] is live_points
    assert frozen.points_by_source["rgbd"] is not writable_points
    writable_points[0, 0] = 9.0
    assert frozen.points_by_source["rgbd"][0, 0] == pytest.approx(0.7)
    assert not frozen.points_by_source["rgbd"].flags.writeable


def _shadow_snapshot(
    module,
    *,
    identity,
    odom_stamp_ns,
    mid360_stamp_ns,
    rgbd_stamp_ns,
):
    return module.QualifiedCollisionSnapshot(
        acquired_at_s=float(odom_stamp_ns) / 1000.0,
        odom_stamp_ns=odom_stamp_ns,
        points_by_source={},
        source_metadata={
            "mid360": {
                "stamp_ns": mid360_stamp_ns,
                "publisher_gid": "mid360-writer",
            },
            "rgbd": {
                "stamp_ns": rgbd_stamp_ns,
                "publisher_gid": "rgbd-writer",
            },
        },
        identity=identity,
    )


def test_shadow_sensor_identity_uses_raw_generation_not_joined_odometry():
    module = load_module()
    first = _shadow_snapshot(
        module,
        identity="join-a",
        odom_stamp_ns=1000,
        mid360_stamp_ns=101,
        rgbd_stamp_ns=201,
    )
    same_sources_new_odom = _shadow_snapshot(
        module,
        identity="join-b",
        odom_stamp_ns=1100,
        mid360_stamp_ns=101,
        rgbd_stamp_ns=201,
    )
    newer_rgbd = _shadow_snapshot(
        module,
        identity="join-c",
        odom_stamp_ns=1200,
        mid360_stamp_ns=101,
        rgbd_stamp_ns=202,
    )

    first_key = module._shadow_sensor_observation_identity(first, required=True)
    repeated_key = module._shadow_sensor_observation_identity(
        same_sources_new_odom, required=True
    )
    newer_key = module._shadow_sensor_observation_identity(
        newer_rgbd, required=True
    )

    assert first_key == repeated_key
    assert newer_key[0] != first_key[0]
    assert first_key[1:] == (
        "raw_source_gid_and_stamp_pair",
        {"mid360": 101, "rgbd": 201},
        {"mid360": "mid360-writer", "rgbd": "rgbd-writer"},
    )

    invalid_gid = _shadow_snapshot(
        module,
        identity="join-invalid-gid",
        odom_stamp_ns=1300,
        mid360_stamp_ns=102,
        rgbd_stamp_ns=203,
    )
    invalid_gid.source_metadata["rgbd"]["publisher_gid"] = None
    with pytest.raises(ValueError, match="publisher GID for rgbd"):
        module._shadow_sensor_observation_identity(invalid_gid, required=True)


def test_shadow_memory_deduplicates_any_replayed_sensor_generation_and_traces():
    module = load_module()
    tracker = module.AlphaBetaObstacleTracker(module.G1_ALPHA_BETA_TRACK_CONFIG)
    cluster = SimpleNamespace(
        point_count=20,
        centroid_xyz=(1.0, 0.0, 0.5),
        dimensions_xyz=(0.2, 0.2, 0.5),
        sources=("mid360", "rgbd"),
    )
    trace = {}
    seen = set()
    identity = None
    tracks = ()

    def ingest(snapshot, observation_time_s, planning_sequence):
        nonlocal identity, tracks
        identity, tracks, _ = module._record_shadow_obstacle_observation(
            tracker=tracker,
            snapshot=snapshot,
            clusters=(cluster,),
            pose_map=(0.0, 0.0, 0.0),
            observation_time_s=observation_time_s,
            processed_time_s=observation_time_s + 0.05,
            started_time_s=0.0,
            trace=trace,
            planning_sequence=planning_sequence,
            planning_result_outcome="discarded",
            discard_reason="advisory superseded",
            last_observation_identity=identity,
            seen_observation_identities=seen,
            latest_tracks=tracks,
            required_metadata=True,
        )

    generation_a = _shadow_snapshot(
        module,
        identity="join-a",
        odom_stamp_ns=1000,
        mid360_stamp_ns=101,
        rgbd_stamp_ns=201,
    )
    generation_b = _shadow_snapshot(
        module,
        identity="join-b",
        odom_stamp_ns=1200,
        mid360_stamp_ns=102,
        rgbd_stamp_ns=201,
    )
    replay_a_new_join = _shadow_snapshot(
        module,
        identity="join-a-replayed",
        odom_stamp_ns=1300,
        mid360_stamp_ns=101,
        rgbd_stamp_ns=201,
    )
    generation_c = _shadow_snapshot(
        module,
        identity="join-c",
        odom_stamp_ns=1400,
        mid360_stamp_ns=103,
        rgbd_stamp_ns=202,
    )

    ingest(generation_a, 1.0, 1)
    ingest(generation_b, 1.2, 2)
    ingest(replay_a_new_join, 1.3, 3)
    ingest(generation_c, 1.4, 4)

    events = trace["obstacle_track_observations"]
    assert [event["outcome"] for event in events] == [
        "updated",
        "updated",
        "duplicate_skipped",
        "updated",
    ]
    assert events[2]["collision_snapshot_identity"] == "join-a-replayed"
    assert events[2]["collision_snapshot_odom_stamp_ns"] == 1300
    assert events[2]["source_stamps_ns"] == {
        "mid360": 101,
        "rgbd": 201,
    }
    assert events[-1]["tracks"][0]["hits"] == 3
    assert events[-1]["tracks"][0]["state"] == "STATIC"
    assert all(
        event["authority"] == "shadow_only_no_motion_authority"
        and event["stores_raw_points"] is False
        and event["current_cluster_source"]
        == "exact_snapshot_before_temporal_persistence"
        for event in events
    )
    assert trace["obstacle_track_memory_summary"] == {
        "authority": "shadow_only_no_motion_authority",
        "stores_raw_points": False,
        "unique_updates": 3,
        "duplicate_skips": 1,
        "discarded_plans_ingested": 3,
        "invalid_observation_skips": 0,
        "errors": 0,
        "last_observation_identity": events[-1]["observation_identity"],
        "update_trigger": "completed_unique_raw_planning_sensor_generation",
        "deduplication_key": "raw_source_gid_and_stamp_pair",
    }
    # JSON serialization proves the evidence retained compact track state,
    # not NumPy point arrays from either raw source.
    encoded = json.dumps(trace, allow_nan=False)
    assert "points_by_source" not in encoded


def test_shadow_invalid_or_failed_observation_never_raises_or_mutates_authority():
    module = load_module()

    class MustNotUpdate:
        def update(self, *_args, **_kwargs):
            raise AssertionError("invalid observation reached tracker")

    trace = {"route_authority": {"sentinel": "unchanged"}}
    snapshot = _shadow_snapshot(
        module,
        identity="invalid-join",
        odom_stamp_ns=1000,
        mid360_stamp_ns=101,
        rgbd_stamp_ns=201,
    )
    seen = set()
    state = module._record_shadow_obstacle_observation(
        tracker=MustNotUpdate(),
        snapshot=snapshot,
        clusters=(),
        pose_map=(0.0, 0.0, 0.0),
        observation_time_s=1.0,
        processed_time_s=1.1,
        started_time_s=0.0,
        trace=trace,
        planning_sequence=7,
        planning_result_outcome="discarded",
        discard_reason="invalid planner input",
        last_observation_identity=None,
        seen_observation_identities=seen,
        latest_tracks=(),
        required_metadata=True,
        observation_valid=False,
    )

    assert state == (None, (), 1)
    assert trace["route_authority"] == {"sentinel": "unchanged"}
    assert trace["obstacle_track_observations"][0]["outcome"] == (
        "invalid_observation_skipped"
    )
    assert trace["obstacle_track_memory_summary"]["invalid_observation_skips"] == 1

    failed_state = module._record_shadow_obstacle_observation(
        tracker=MustNotUpdate(),
        snapshot=snapshot,
        clusters=(),
        pose_map=(0.0, 0.0, 0.0),
        observation_time_s=1.0,
        processed_time_s=1.1,
        started_time_s=0.0,
        trace=trace,
        planning_sequence=8,
        planning_result_outcome="discarded",
        discard_reason="advisory superseded",
        last_observation_identity=None,
        seen_observation_identities=seen,
        latest_tracks=(),
        required_metadata=True,
        observation_valid=True,
    )
    assert failed_state == (None, (), 2)
    assert seen == set()
    assert trace["route_authority"] == {"sentinel": "unchanged"}
    failure = trace["obstacle_track_observations"][1]
    assert failure["outcome"] == "diagnostic_error"
    assert failure["error"]["type"] == "AssertionError"
    assert trace["obstacle_track_memory_summary"]["errors"] == 1


def test_empty_current_async_clusters_do_not_fall_back_to_persistent_clusters():
    module = load_module()
    raw_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="persistent test result",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (1.0, 0.0)),
        path_base_xy=((0.0, 0.0), (1.0, 0.0)),
        clusters=(object(),),
        evidence={"classification": module.RAW_PATH_CLEAR_DIRECT},
        evidence_digest="c" * 64,
    )
    common = {
        "request": object(),
        "raw_result": raw_result,
        "stable_planner": object(),
        "recovery_decision": None,
        "recovery_planner": object(),
        "recovery_error": None,
        "startup_sweep_complete_after_plan": True,
        "raw_planning_duration_s": 0.01,
        "total_planning_duration_s": 0.02,
    }

    current_empty = module.AsyncRawPlanningResult(
        **common, observation_clusters=()
    )
    legacy_missing = module.AsyncRawPlanningResult(**common)

    assert module._async_shadow_observation_clusters(current_empty) == ()
    assert module._async_shadow_observation_clusters(legacy_missing) == (
        raw_result.clusters[0],
    )


def test_async_raw_worker_shutdown_is_bounded_for_wedged_planner(monkeypatch):
    module = load_module()
    entered = module.threading.Event()
    release = module.threading.Event()

    def blocked_compute(*_args):
        entered.set()
        release.wait(timeout=1.0)
        return None

    monkeypatch.setattr(module, "_compute_async_raw_plan", blocked_compute)
    worker = module.AsyncRawPlanningWorker()
    worker.submit(object(), object(), object())
    assert entered.wait(timeout=0.25)

    started = module.time.perf_counter()
    shutdown = worker.close(timeout_s=0.01)
    elapsed = module.time.perf_counter() - started
    assert elapsed < 0.10
    assert shutdown == {
        "had_outstanding": True,
        "wait_limit_s": 0.01,
        "completed_within_limit": False,
        "detached_daemon": True,
    }
    assert worker.pending is False
    release.set()


def test_async_raw_result_rejects_stale_and_superseded_contexts():
    module = load_module()
    snapshot = module._freeze_collision_snapshot_for_planning(
        module.QualifiedCollisionSnapshot(
            acquired_at_s=1.0,
            odom_stamp_ns=1,
            points_by_source=_two_raw_sources(),
            source_metadata={},
            identity="async-validation",
        )
    )
    request = module.AsyncRawPlanningRequest(
        sequence=1,
        control_epoch=7,
        submitted_at_s=1.0,
        observation_time_s=1.0,
        snapshot=snapshot,
        pose_map=(0.0, 0.0, 0.0),
        goal_base_xy=(1.0, 0.0),
        previous_command=(0.1, 0.0, 0.0),
        previous_mode="track",
        planner_previous_command=(0.1, 0.0, 0.0),
        planner_previous_mode="track",
        stopped_start_probe=False,
        recovery_command_context=False,
        recovery_lease_active=False,
        startup_sweep_pending=False,
        committed_prefix_status=None,
        state_signature=("same",),
        route_identity="route",
    )
    raw_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason="test",
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={"classification": module.RAW_PATH_BLOCKED},
        evidence_digest="b" * 64,
    )
    result = module.AsyncRawPlanningResult(
        request=request,
        raw_result=raw_result,
        stable_planner=object(),
        recovery_decision=None,
        recovery_planner=object(),
        recovery_error=None,
        startup_sweep_complete_after_plan=True,
        raw_planning_duration_s=0.01,
        total_planning_duration_s=0.02,
    )
    common = {
        "now_s": 1.10,
        "current_pose_map": (0.01, 0.0, 0.0),
        "current_previous_command": (0.1, 0.0, 0.0),
        "current_previous_mode": "track",
        "control_epoch": 7,
        "state_signature": ("same",),
    }
    assert module._async_raw_plan_rejection_reason(result, **common) is None
    assert "epoch" in module._async_raw_plan_rejection_reason(
        result, **{**common, "control_epoch": 8}
    )
    assert "authority" in module._async_raw_plan_rejection_reason(
        result, **{**common, "state_signature": ("changed",)}
    )
    assert "motion mode" in module._async_raw_plan_rejection_reason(
        result, **{**common, "current_previous_mode": "rotate"}
    )
    assert "pose moved" in module._async_raw_plan_rejection_reason(
        result, **{**common, "current_pose_map": (0.09, 0.0, 0.0)}
    )
    assert module._async_raw_plan_rejection_reason(
        result, **{**common, "now_s": 1.31}
    ) is None
    assert module._async_raw_plan_requires_current_revalidation(
        result, now_s=1.31
    ) is True
    assert "planner-state age" in module._async_raw_plan_rejection_reason(
        result, **{**common, "now_s": 1.81}
    )


def test_async_worker_stale_rejection_keeps_live_authority_state_transactional():
    module = load_module()

    blocked = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason="worker-only blocked result",
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_BLOCKED,
            "terminal_local_path": False,
        },
        evidence_digest="8" * 64,
    )

    class StablePlanner:
        def __init__(self, state="live-stable"):
            self.state = state

        def fork(self):
            return StablePlanner(self.state)

        def plan(self, *_args, **_kwargs):
            self.state = "prospective-stable"
            return blocked

    class RecoveryPlanner:
        startup_observation_sweep_complete = True

        def __init__(self):
            self.state = "live-recovery"

        def plan(self, *_args, **_kwargs):
            self.state = "prospective-recovery"
            return module.ActiveRecoveryDecision(
                state=module.ACTIVE_RECOVERY_BLOCKED,
                reason="worker-only recovery result",
                selected=None,
                candidates=(),
                evidence={"classification": module.ACTIVE_RECOVERY_BLOCKED},
                evidence_digest="9" * 64,
            )

    installed_path = module.ActiveRawPath(
        points_map=((0.0, 0.0), (1.0, 0.0)),
        endpoint_is_terminal=True,
        status=module.RAW_PATH_CLEAR_DIRECT,
        selected_side=None,
        selected_candidate_name="DIRECT",
        selected_middle_gap=None,
        evidence_digest="7" * 64,
        snapshot_identity="installed-snapshot",
    )
    switch = module.RawPathSwitchState(
        active_key=(module.RAW_PATH_CLEAR_DIRECT, None, None, True),
        pending_key=(module.RAW_PATH_DETOUR, "LEFT", "LEFT", False),
        pending_since_s=0.20,
        pending_samples=2,
        pending_source_stamps=(8, 9),
    )
    switch_before = dict(switch.__dict__)
    signature = module._raw_planning_state_signature(
        active_path=installed_path,
        committed_path=installed_path,
        active_recovery_key=None,
        stopped_handoff_pending=False,
        raw_final_yaw_armed=False,
        raw_path_unqualified=False,
        switch_state=switch,
    )
    snapshot = module._freeze_collision_snapshot_for_planning(
        module.QualifiedCollisionSnapshot(
            acquired_at_s=1.0,
            odom_stamp_ns=1,
            points_by_source=_two_raw_sources(),
            source_metadata={
                "mid360": {"stamp_ns": 10},
                "rgbd": {"stamp_ns": 20},
            },
            identity="transaction-snapshot",
        )
    )
    request = module.AsyncRawPlanningRequest(
        sequence=4,
        control_epoch=3,
        submitted_at_s=1.0,
        observation_time_s=1.0,
        snapshot=snapshot,
        pose_map=(0.0, 0.0, 0.0),
        goal_base_xy=(1.0, 0.0),
        previous_command=(0.0, 0.0, 0.0),
        previous_mode="track",
        planner_previous_command=(0.0, 0.0, 0.0),
        planner_previous_mode="track",
        stopped_start_probe=False,
        recovery_command_context=False,
        recovery_lease_active=False,
        # Force both prospective planners to advance so the test proves that
        # neither mutated copy leaks when this transaction is later stale.
        startup_sweep_pending=True,
        committed_prefix_status=module.RAW_PATH_CLEAR_DIRECT,
        state_signature=signature,
        route_identity="transaction-route",
    )
    live_stable = StablePlanner()
    live_recovery = RecoveryPlanner()
    worker = module.AsyncRawPlanningWorker()
    try:
        worker.submit(request, live_stable, live_recovery)
        deadline = module.time.monotonic() + 1.0
        result = None
        while result is None and module.time.monotonic() < deadline:
            module.time.sleep(0.005)
            result = worker.take_ready()
        assert result is not None
    finally:
        worker.close()

    # The worker demonstrably advanced only its prospective state copies.
    assert result.stable_planner is not live_stable
    assert result.recovery_planner is not live_recovery
    assert result.stable_planner.state == "prospective-stable"
    assert result.recovery_planner.state == "prospective-recovery"
    assert live_stable.state == "live-stable"
    assert live_recovery.state == "live-recovery"

    rejection = module._async_raw_plan_rejection_reason(
        result,
        now_s=1.81,
        current_pose_map=(0.0, 0.0, 0.0),
        current_previous_command=(0.0, 0.0, 0.0),
        current_previous_mode="track",
        control_epoch=3,
        state_signature=signature,
    )
    assert "planner-state age" in rejection
    assert dict(switch.__dict__) == switch_before
    assert installed_path.points_map == ((0.0, 0.0), (1.0, 0.0))
    assert installed_path.snapshot_identity == "installed-snapshot"
    assert live_stable.state == "live-stable"
    assert live_recovery.state == "live-recovery"


def test_async_worker_keeps_completed_startup_after_normal_travel_and_older_snapshot():
    module = load_module()
    planner = module.ActiveLocalRecoveryPlanner(replace(
        module.G1_ACTIVE_LOCAL_RECOVERY_CONFIG,
        startup_observation_sweep_rad=0.20,
        startup_observation_tolerance_rad=0.02,
    ))
    nominal = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT, reason="clear worker route",
        selected_side=None, waypoints_base_xy=((0.0, 0.0), (2.0, 0.0)),
        path_base_xy=((0.0, 0.0), (2.0, 0.0)), clusters=(),
        evidence={"classification": module.RAW_PATH_CLEAR_DIRECT, "terminal_local_path": False},
        evidence_digest="a" * 64,
    )

    def plan(now, pose):
        return planner.plan(
            _two_raw_sources(), (2.0, 0.0), current_pose_map=pose,
            observation_time_s=now, route_identity="heartbeat-route",
            nominal_result=nominal,
        )

    plan(1.0, (0.0, 0.0, 0.0))
    assert planner.record_executed_startup_command("ROTATE_LEFT", (0.0, 0.0, 0.0), 1.01)
    plan(1.8, (0.0, 0.0, 0.19))
    assert planner.record_executed_startup_command("ROTATE_RIGHT", (0.0, 0.0, 0.19), 1.81)
    plan(3.4, (0.0, 0.0, -0.19))
    assert planner.startup_observation_sweep_complete
    planner.retire_active_primitive()
    for index in range(91):
        assert planner.observe_execution_context(
            current_pose_map=(index * 0.01, 0.0, -0.19),
            observation_time_s=3.4 + index * 0.05,
            route_identity="heartbeat-route",
        ) is None

    class StablePlanner:
        def fork(self):
            return StablePlanner()

        def plan(self, *_args, **_kwargs):
            return nominal

    snapshot = module._freeze_collision_snapshot_for_planning(module.QualifiedCollisionSnapshot(
        acquired_at_s=7.85, odom_stamp_ns=1, points_by_source=_two_raw_sources(),
        source_metadata={"mid360": {"stamp_ns": 10}, "rgbd": {"stamp_ns": 20}},
        identity="delayed-normal-travel",
    ))
    request = module.AsyncRawPlanningRequest(
        sequence=1, control_epoch=3, submitted_at_s=7.90, observation_time_s=7.85,
        snapshot=snapshot, pose_map=(0.89, 0.0, -0.19), goal_base_xy=(2.0, 0.0),
        previous_command=(0.0, 0.0, 0.0), previous_mode="active_direct",
        planner_previous_command=(0.0, 0.0, 0.0), planner_previous_mode="track",
        stopped_start_probe=False, recovery_command_context=True,
        recovery_lease_active=False, startup_sweep_pending=False,
        committed_prefix_status=None, state_signature=("complete-sweep",),
        route_identity="heartbeat-route",
    )
    worker = module.AsyncRawPlanningWorker()
    try:
        worker.submit(request, StablePlanner(), planner)
        deadline = module.time.monotonic() + 1.0
        result = None
        while result is None and module.time.monotonic() < deadline:
            module.time.sleep(0.005)
            result = worker.take_ready()
        assert result is not None
    finally:
        worker.close()
    assert result.recovery_error is None
    assert result.recovery_decision.evidence["reset_reason"] is None
    assert result.recovery_decision.selected.name == "DIRECT"
    assert result.startup_sweep_complete_after_plan
    assert planner.observe_execution_context(
        current_pose_map=(0.92, 0.0, -0.19), observation_time_s=8.0,
        route_identity="heartbeat-route",
    ) is None
    assert module._async_raw_plan_rejection_reason(
        result, now_s=8.0, current_pose_map=(0.92, 0.0, -0.19),
        current_previous_command=(0.0, 0.0, 0.0), current_previous_mode="active_direct",
        control_epoch=3, state_signature=("complete-sweep",),
    ) is None
    assert result.recovery_planner.merge_execution_context_from(planner)
    assert result.recovery_planner.startup_observation_sweep_complete
    assert result.recovery_planner.execution_context_revision == planner.execution_context_revision


def test_async_selected_path_revalidation_uses_current_snapshot_and_is_evidenced(
    monkeypatch,
):
    module = load_module()
    proposal_points = _two_raw_sources()
    current_points = _two_raw_sources()
    proposal_snapshot = module.QualifiedCollisionSnapshot(
        acquired_at_s=1.0,
        odom_stamp_ns=10,
        points_by_source=proposal_points,
        source_metadata={
            "mid360": {"stamp_ns": 10},
            "rgbd": {"stamp_ns": 20},
        },
        identity="proposal-snapshot",
    )
    current_snapshot = module.QualifiedCollisionSnapshot(
        acquired_at_s=1.34,
        odom_stamp_ns=11,
        points_by_source=current_points,
        source_metadata={
            "mid360": {"stamp_ns": 11},
            "rgbd": {"stamp_ns": 21},
        },
        identity="current-snapshot",
    )
    raw_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="prospective direct route",
        selected_side=None,
        waypoints_base_xy=((1.0, 0.0),),
        path_base_xy=((0.0, 0.0), (1.0, 0.0)),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_CLEAR_DIRECT,
            "selected_candidate_name": "DIRECT",
            "terminal_local_path": True,
        },
        evidence_digest="a" * 64,
    )
    request = module.AsyncRawPlanningRequest(
        sequence=5,
        control_epoch=2,
        submitted_at_s=1.0,
        observation_time_s=1.0,
        snapshot=proposal_snapshot,
        pose_map=(0.0, 0.0, 0.0),
        goal_base_xy=(1.0, 0.0),
        previous_command=(0.0, 0.0, 0.0),
        previous_mode="track",
        planner_previous_command=(0.0, 0.0, 0.0),
        planner_previous_mode="track",
        stopped_start_probe=False,
        recovery_command_context=False,
        recovery_lease_active=False,
        startup_sweep_pending=False,
        committed_prefix_status=None,
        state_signature=("unchanged",),
        route_identity="revalidation-route",
    )
    result = module.AsyncRawPlanningResult(
        request=request,
        raw_result=raw_result,
        stable_planner=object(),
        recovery_decision=None,
        recovery_planner=object(),
        recovery_error=None,
        startup_sweep_complete_after_plan=True,
        raw_planning_duration_s=0.31,
        total_planning_duration_s=0.34,
    )
    captured = {}

    class ClearRevalidation:
        clear = True
        reason = "current raw snapshot keeps the selected path clear"

        def as_dict(self):
            return {
                "clear": True,
                "raw_command_guard_required": True,
                "evidence": {
                    "candidate_search_performed": False,
                    "clustering_performed": False,
                    "raw_command_guard_required": True,
                    "authority": "advisory_geometry_revalidation_only",
                },
            }

    def record_revalidation(points_by_source, path_base_xy, **kwargs):
        captured["points_by_source"] = points_by_source
        captured["path_base_xy"] = tuple(path_base_xy)
        captured["kwargs"] = kwargs
        return ClearRevalidation()

    monkeypatch.setattr(module, "revalidate_raw_cloud_path", record_revalidation)
    clear, reason, evidence = module._revalidate_async_raw_plan_geometry(
        result,
        now_s=1.35,
        current_pose_map=(0.02, 0.0, 0.0),
        current_snapshot=current_snapshot,
        current_previous_command=(0.08, 0.0, 0.01),
        current_previous_mode="track",
        goal_pose=(1.0, 0.0, 0.0),
        require_exact_stamps=True,
    )

    assert clear is True
    assert reason is None
    assert captured["points_by_source"] is current_points
    # Retain the installed first vertex behind the latest pose. Prepending a
    # new zero/projection connector would certify a different tracker path.
    assert captured["path_base_xy"][0] == pytest.approx((-0.02, 0.0))
    assert captured["path_base_xy"][-1] == pytest.approx((0.98, 0.0))
    assert captured["kwargs"]["initial_previous_command"] == pytest.approx(
        (0.08, 0.0, 0.01)
    )
    assert captured["kwargs"]["initial_previous_mode"] == "track"
    assert captured["kwargs"]["candidate_name"] == "DIRECT"
    assert evidence["proposal_snapshot_identity"] == "proposal-snapshot"
    assert evidence["current_snapshot_identity"] == "current-snapshot"
    assert evidence["proposal_source_stamps"] == [10, 20]
    assert evidence["current_source_stamps"] == [11, 21]
    assert evidence["outcome"] == "CLEAR"
    assert evidence["raw_command_guard_still_required"] is True
    assert evidence["selected"]["evidence"] == {
        "candidate_search_performed": False,
        "clustering_performed": False,
        "raw_command_guard_required": True,
        "authority": "advisory_geometry_revalidation_only",
    }


def test_reviewed_plan_v2_round_trip_and_command_line_binding(tmp_path):
    from g1_nav_dashboard.reviewed_plan_v2 import (
        LoadedReviewedPlan,
        load_reviewed_plan as load_shared_reviewed_plan,
    )

    module = load_module()
    plan = tmp_path / "reviewed.plan.json"
    document = _reviewed_v2_document(module)
    plan.write_text(json.dumps(document), encoding="utf-8")

    reviewed = module.load_reviewed_plan(
        str(plan), (0.0, 0.0, 0.0), (0.5, 0.1, 0.2)
    )
    shared = load_shared_reviewed_plan(
        plan,
        expected_mission_start=(0.0, 0.0, 0.0),
        expected_final_target=(0.5, 0.1, 0.2),
        max_age_seconds=module.REVIEWED_PLAN_MAX_AGE_SECONDS,
        future_tolerance_seconds=module.REVIEWED_PLAN_FUTURE_TOLERANCE_SECONDS,
    )
    assert module.ReviewedPlan is LoadedReviewedPlan
    assert reviewed == shared
    assert reviewed.points == ((0.0, 0.0), (0.25, 0.05), (0.5, 0.1))
    assert reviewed.planned_from == (0.0, 0.0, 0.0)
    assert reviewed.final_target == (0.5, 0.1, 0.2)
    assert reviewed.route_endpoint == (0.5, 0.1, 0.2)
    assert reviewed.terminal is True
    assert reviewed.staging is False
    assert reviewed.review_request_generation == 3
    assert reviewed.path_request_generation == 6
    assert reviewed.path_request_stamp_ns == 100
    assert reviewed.path_stamp_ns == 200
    assert reviewed.global_costmap_stamp_ns == 50
    assert len(reviewed.route_context_digest) == 64
    assert reviewed.path == plan.resolve()

    with pytest.raises(ValueError, match="final_target does not match"):
        module.load_reviewed_plan(
            str(plan), (0.0, 0.0, 0.0), (0.6, 0.1, 0.2)
        )


def test_reviewed_plan_v1_is_rejected(tmp_path):
    module = load_module()
    plan = tmp_path / "old.plan.json"
    plan.write_text(
        json.dumps({"schema_version": 1, "frame_id": "map"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="document fields mismatch|schema_version"):
        module.load_reviewed_plan(
            str(plan), (0.0, 0.0, 0.0), (0.5, 0.1, 0.2)
        )


def test_reviewed_plan_v2_rejects_stale_handoff(tmp_path):
    module = load_module()
    document = _reviewed_v2_document(module)
    document["created_at_utc"] = (
        datetime.now(timezone.utc)
        - timedelta(seconds=module.REVIEWED_PLAN_MAX_AGE_SECONDS + 1.0)
    ).isoformat()
    plan = tmp_path / "stale.plan.json"
    plan.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        module.load_reviewed_plan(
            str(plan), (0.0, 0.0, 0.0), (0.5, 0.1, 0.2)
        )


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda doc: doc["path"]["points"][1].__setitem__(0, 0.3), "digest mismatch"),
        (lambda doc: doc["path_request"].__setitem__("generation", 0), "positive integer"),
        (lambda doc: doc["path"].__setitem__("stamp_ns", 99), "predates"),
        (lambda doc: doc["path"].__setitem__("source", "planner_topic"), "action_result"),
        (lambda doc: doc["route"].__setitem__("staging", True), "exactly one"),
        (lambda doc: doc["global_costmap"].__setitem__("cell_count", 3), "mismatch"),
        (lambda doc: doc["generations"].__setitem__("unexpected", 7), "fields mismatch"),
    ],
)
def test_reviewed_plan_v2_rejects_malformed_or_mismatched_identity(
    tmp_path, mutation, match
):
    module = load_module()
    document = _reviewed_v2_document(module)
    mutation(document)
    plan = tmp_path / "invalid.plan.json"
    plan.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        module.load_reviewed_plan(
            str(plan), (0.0, 0.0, 0.0), (0.5, 0.1, 0.2)
        )


def test_nonterminal_reviewed_plan_executes_only_its_staging_endpoint(
    tmp_path, monkeypatch, capsys
):
    module = load_module()
    plan = tmp_path / "staging.plan.json"
    final_target = (2.0, 0.1, 0.2)
    route_endpoint = (0.5, 0.1, 0.2)
    document = _reviewed_v2_document(
        module,
        terminal=False,
        final_target=final_target,
        route_endpoint=route_endpoint,
    )
    plan.write_text(json.dumps(document), encoding="utf-8")

    reviewed = module.load_reviewed_plan(
        str(plan), (0.0, 0.0, 0.0), final_target
    )
    assert reviewed.staging is True
    assert reviewed.terminal is False
    assert reviewed.route_endpoint == route_endpoint
    assert reviewed.final_target == final_target

    captured = {}

    class FakeSource:
        def __init__(self, goal, **_kwargs):
            captured["source_goal"] = goal

        def close(self):
            captured["source_closed"] = True

    class FakeClient:
        def SetTimeout(self, value):
            captured["timeout"] = value

        def Init(self):
            captured["client_initialized"] = True

    class FakeLock:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_execute(
        _client,
        _source,
        start,
        goal,
        _duration,
        _trace,
        *,
        route_terminal,
        stop_request,
    ):
        captured["execution_start"] = start
        captured["execution_goal"] = goal
        captured["route_terminal"] = route_terminal
        captured["stop_request"] = stop_request
        return {
            "status": "staging_reached",
            "reason": "non-terminal staging endpoint reached",
            "goal_distance_m": 0.01,
        }

    monkeypatch.setattr(module, "NavigationSource", FakeSource)
    monkeypatch.setattr(module, "execute_raw_guarded_reviewed_path", fake_execute)
    monkeypatch.setattr(module, "_configure_local_ros_environment", lambda: None)
    monkeypatch.setattr(module.base, "CommandOwnerLock", FakeLock)
    monkeypatch.setattr(module.base.planar, "validate_interface", lambda _value: None)
    monkeypatch.setattr(module.base.planar, "resolve_sdk_root", lambda _value: tmp_path)
    monkeypatch.setattr(
        module.base.planar,
        "load_sdk",
        lambda _value: {
            "origin": "fake-sdk",
            "ChannelFactoryInitialize": lambda *_args: None,
            "LocoClient": FakeClient,
        },
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))

    output = tmp_path / "staging-trace.json"
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "2.0", "--goal-y", "0.1",
            "--goal-yaw", "0.2", "--initial-plan", str(plan), "--output", str(output),
            "--execute", "--feet-loaded", "--harness", "--clear-area",
            "--operator-ready", "--require-fused-obstacle-guard",
            "--confirmation", module.CONFIRMATION,
        ]
    )
    assert result == 0
    assert captured["source_goal"] == route_endpoint
    assert captured["execution_goal"] == route_endpoint
    assert captured["route_terminal"] is False
    assert isinstance(captured["stop_request"], module.OperatorStopRequest)
    assert captured["source_closed"] is True
    trace = json.loads(output.read_text(encoding="utf-8"))
    assert trace["goal"] == {"x": 2.0, "y": 0.1, "yaw": 0.2}
    assert trace["execution_endpoint"] == {
        "x": 0.5,
        "y": 0.1,
        "yaw": 0.2,
        "terminal": False,
    }
    assert trace["status"] == "staging_reached"
    console = capsys.readouterr().out
    assert "[STAGING STOP]" in console
    assert "[COMPLETE]" not in console


def test_nonterminal_raw_guarded_route_stops_without_final_yaw_or_success(
    monkeypatch,
):
    module = load_module()

    class Clock:
        def __init__(self):
            self.value = 0.0

        def __call__(self):
            self.value += 0.1
            return self.value

    class FakeSource:
        path_points = ((0.0, 0.0), (0.5, 0.0))
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.pose_calls = 0
            self.collision_calls = 0
            self.last_collision_points_base = _two_raw_sources()
            self.last_collision_snapshot_metadata = {}

        def poll(self, _timeout):
            return None

        def current_map_pose(self, _now):
            self.pose_calls += 1
            if self.pose_calls == 1:
                return (0.0, 0.0, math.pi), {}
            return (0.45, 0.0, math.pi), {}

        def collision_guard(self, *_args):
            self.collision_calls += 1
            return {"state": "CLEAR", "sources": {}}

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

    client = FakeClient()
    clock = Clock()
    trace = {"samples": [], "fsm_samples": []}
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None)

    source = FakeSource()
    result = module.execute_raw_guarded_reviewed_path(
        client,
        source,
        (0.0, 0.0, 0.0),
        (0.5, 0.0, math.pi / 2.0),
        10.0,
        trace,
        route_terminal=False,
        monotonic=clock,
        sleep=lambda _duration: None,
    )

    assert result["status"] == "staging_reached"
    assert "final mission target was not reached" in result["reason"]
    assert client.commands
    assert all(command[:3] == (0.0, 0.0, 0.0) for command in client.commands)
    assert source.collision_calls >= len(client.commands)
    assert trace["final_map_pose"]["yaw"] == pytest.approx(math.pi)


def test_rotation_pauses_but_does_not_erase_translation_budget():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "track", 0.20, 0.20)
    assert not watchdog.observe(9.9, "track", 0.20, 0.20)
    assert watchdog.age_s(9.9) == pytest.approx(9.9)
    assert not watchdog.observe(9.9, "rotate", 0.20, 0.0)
    assert not watchdog.observe(39.9, "rotate", 0.20, 0.0)
    assert not watchdog.observe(39.9, "track", 0.20, 0.20)
    assert watchdog.observe(40.0, "track", 0.20, 0.20)


def test_long_initial_rotation_does_not_consume_translation_budget():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "rotate", 0.50, 0.0)
    assert not watchdog.observe(15.0, "rotate", 0.50, 0.0)
    assert not watchdog.observe(15.0, "track", 0.50, 0.20)
    assert not watchdog.observe(24.99, "track", 0.50, 0.20)
    assert watchdog.observe(25.0, "track", 0.50, 0.20)


def test_reverse_counts_as_translation_for_stall_detection():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=2.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(1.0, "reverse", 0.30, -0.20)
    assert not watchdog.observe(2.9, "reverse", 0.28, -0.20)
    assert watchdog.observe(3.0, "reverse", 0.28, -0.20)


def test_active_direct_counts_as_goal_directed_translation_for_stall_detection():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=2.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(1.0, "active_direct", 1.00, 0.20)
    assert not watchdog.observe(2.9, "active_direct", 0.99, 0.20)
    assert watchdog.observe(3.0, "active_direct", 0.99, 0.20)


def test_required_progress_restarts_translation_window():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "track", 0.50, 0.20)
    assert not watchdog.observe(9.0, "track", 0.475, 0.20)
    assert watchdog.anchor_distance == pytest.approx(0.475)
    assert watchdog.age_s(9.0) == pytest.approx(0.0)
    assert not watchdog.observe(18.9, "track", 0.46, 0.20)
    assert watchdog.observe(19.0, "track", 0.46, 0.20)


def test_progress_during_rotation_restarts_translation_window():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "track", 0.50, 0.20)
    assert not watchdog.observe(9.9, "track", 0.50, 0.20)
    assert not watchdog.observe(9.9, "rotate", 0.475, 0.0)
    assert watchdog.anchor_distance == pytest.approx(0.475)
    assert watchdog.age_s(9.9) == pytest.approx(0.0)


def test_low_speed_does_not_count_as_active_translation():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        minimum_active_speed_mps=0.10,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "track", 0.50, 0.099)
    assert not watchdog.observe(30.0, "track", 0.50, 0.099)
    assert watchdog.age_s(30.0) == pytest.approx(0.0)
    assert not watchdog.observe(30.0, "track", 0.50, 0.10)
    assert watchdog.observe(40.0, "track", 0.50, 0.10)


def test_scheduler_gap_is_capped_at_firmware_watchdog_interval():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        maximum_sample_interval_s=0.25,
    )
    assert not watchdog.observe(0.0, "track", 0.50, 0.20)
    assert not watchdog.observe(1.0, "track", 0.50, 0.20)
    assert watchdog.age_s(1.0) == pytest.approx(0.25)


def test_direction_change_starts_a_new_translation_window():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=10.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "track", 0.50, 0.20)
    assert not watchdog.observe(9.9, "track", 0.50, 0.20)
    assert not watchdog.observe(9.9, "brake", 0.50, 0.0)
    assert not watchdog.observe(20.0, "reverse", 0.50, -0.20)
    assert watchdog.age_s(20.0) == pytest.approx(0.0)
    assert not watchdog.observe(29.99, "reverse", 0.50, -0.20)
    assert watchdog.observe(30.0, "reverse", 0.50, -0.20)


def test_nontranslation_modes_never_raise_translation_stall():
    module = load_module()
    watchdog = module.TranslationProgressWatchdog(
        window_s=1.0,
        improvement_m=0.025,
        maximum_sample_interval_s=60.0,
    )
    assert not watchdog.observe(0.0, "track", 0.50, 0.20)
    assert not watchdog.observe(1.0, "final_yaw", 0.50, 0.0)
    assert watchdog.age_s(1.0) == pytest.approx(1.0)
    assert not watchdog.observe(2.0, "arrived", 0.50, 0.0)
    assert not watchdog.observe(3.0, "brake", 0.50, 0.0)


def test_final_yaw_response_watchdog_fails_closed_after_no_rotation():
    module = load_module()
    watchdog = module.FinalYawResponseWatchdog(
        window_s=3.0,
        minimum_progress_rad=math.radians(0.75),
        maximum_sample_gap_s=0.25,
    )

    watchdog.mark_sent(0.0, "final_yaw", 0.0, 0.09)
    stalled = False
    for index in range(1, 63):
        now = index * 0.05
        stalled = watchdog.evaluate(now, "final_yaw", 0.0)
        if stalled:
            break
        watchdog.mark_sent(now, "final_yaw", 0.0, 0.09)
    assert stalled
    assert now == pytest.approx(3.05)

    # A scheduler gap cannot be mistaken for continuous commanded motion.
    watchdog = module.FinalYawResponseWatchdog(
        window_s=3.0,
        minimum_progress_rad=math.radians(0.75),
        maximum_sample_gap_s=0.25,
    )
    watchdog.mark_sent(0.0, "final_yaw", 0.0, 0.09)
    assert not watchdog.evaluate(1.0, "final_yaw", 0.0)


def test_final_yaw_response_watchdog_resets_on_measured_progress():
    module = load_module()
    watchdog = module.FinalYawResponseWatchdog(
        window_s=3.0,
        minimum_progress_rad=math.radians(0.75),
        maximum_sample_gap_s=0.25,
    )

    watchdog.mark_sent(0.0, "final_yaw", 0.0, 0.09)
    for index in range(1, 59):
        now = index * 0.05
        yaw = math.radians(1.0) if now >= 2.0 else 0.0
        assert not watchdog.evaluate(now, "final_yaw", yaw)
        watchdog.mark_sent(now, "final_yaw", yaw, 0.09)
    assert not watchdog.evaluate(3.1, "arrived", math.radians(1.0))


@pytest.mark.parametrize(
    "trace_name",
    [
        "dashboard_continuous_20260731T085612.928164Z.json",
        "dashboard_continuous_20260731T085808.572714Z.json",
    ],
)
def test_recorded_live_trace_does_not_false_trigger_active_time_stall(trace_name):
    module = load_module()
    trace_path = (
        Path(module.__file__).resolve().parent
        / "telemetry"
        / "navigation"
        / "dashboard_execution"
        / trace_name
    )
    if not trace_path.is_file():
        pytest.skip(f"local live trace is not present: {trace_path}")
    document = json.loads(trace_path.read_text(encoding="utf-8"))
    watchdog = module.TranslationProgressWatchdog()
    for sample in document["samples"]:
        assert not watchdog.observe(
            sample["elapsed_s"],
            sample["mode"],
            sample["goal_distance_m"],
            sample["command"]["vx"],
        )


def test_stall_is_evaluated_before_next_rpc_and_only_successful_rpc_is_marked():
    module = load_module()
    source = open(module.__file__, encoding="utf-8").read()
    execute_source = source.split(
        "def execute_raw_guarded_reviewed_path", 1
    )[1].split("def build_parser", 1)[0]
    evaluate_at = execute_source.index("progress_watchdog.evaluate(")
    rpc_at = execute_source.index("client.SetVelocity(*velocity")
    mark_at = execute_source.index("progress_watchdog.mark_sent(command.mode")
    assert evaluate_at < rpc_at < mark_at


def test_raw_obstacle_hold_longer_than_stall_window_stays_zero_then_resumes(
    monkeypatch,
):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)
    _allow_scripted_pose_teleports(module, monkeypatch)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    clock = Clock()

    class FakeSource:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.guard_calls = 0
            self.last_collision_guard = {"state": "CLEAR"}
            # Non-empty canonical sources with only floor-height points make
            # the independent raw-route provider return CLEAR_DIRECT while
            # this test controls the command-boundary guard transitions.
            self.last_collision_points_base = {
                "mid360": np.array([[1.0, 1.0, 0.0]], dtype=float),
                "rgbd": np.array([[1.0, 1.0, 0.0]], dtype=float),
            }
            self.last_collision_snapshot_metadata = {}
            self.published_paths = []

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            # Remain at the route start throughout an 11+ second obstacle
            # HOLD, then model normal progress after the obstacle is removed.
            resumed = self.guard_calls >= 224 and any(
                command[0] > 0.0 for command in client.commands
            )
            pose = (1.0, 0.0, 0.0) if resumed else (0.0, 0.0, 0.0)
            return pose, {}

        def collision_guard(self, *_args):
            self.guard_calls += 1
            # Call 1 is the initial stationary gate and call 2 permits one
            # nonzero tracking RPC.  More than STALL_WINDOW_SECONDS of later
            # calls are blocked before the source clears and tracking resumes.
            if 3 <= self.guard_calls <= 223:
                self.last_collision_guard = {
                    "state": "BLOCKED",
                    "reason": "movable obstacle in swept footprint",
                }
                raise module.CollisionGuardRecheck(
                    "movable obstacle in swept footprint"
                )
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            return self.last_collision_guard

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    client = FakeClient()
    source = FakeSource()
    trace = {"samples": [], "fsm_samples": []}
    result = module.execute_raw_guarded_reviewed_path(
        client,
        source,
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        20.0,
        trace,
        direct_route=True,
        monotonic=clock,
        sleep=clock.advance,
    )

    assert result["status"] == "success"
    assert len(trace["raw_guard_holds"]) > 200
    assert trace["raw_path_decisions"]
    assert all(
        decision["stable_detour"]["immediate_blocked_not_debounced"] is True
        for decision in trace["raw_path_decisions"]
    )
    assert all(
        decision["stable_detour"]["map_anchored_history"] is True
        for decision in trace["raw_path_decisions"]
    )
    assert any(command[0] > 0.0 for command in client.commands)
    assert sum(command[:3] == (0.0, 0.0, 0.0) for command in client.commands) > 200
    assert clock.now_s > module.STALL_WINDOW_SECONDS


def test_direct_runtime_availability_lapse_holds_zero_reacquires_and_resumes(
    monkeypatch,
):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)
    _allow_scripted_pose_teleports(module, monkeypatch)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def nonzero_count(self):
            return sum(
                abs(command[0]) > 1.0e-9 or abs(command[2]) > 1.0e-9
                for command in self.commands
            )

    clock = Clock()
    client = FakeClient()
    clear_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="direct raw corridor is clear",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (1.0, 0.0)),
        path_base_xy=((0.0, 0.0), (1.0, 0.0)),
        clusters=(),
        evidence={"test": "availability-recovery", "terminal_local_path": True},
        evidence_digest="1" * 64,
    )

    class FakeSource:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.availability_lapses = 0
            self.last_collision_guard = {
                "state": "CLEAR",
                "condition_kind": "CLEAR",
                "recoverable": False,
                "sources": {},
            }
            self.last_collision_points_base = {
                "mid360": np.array([[1.0, 1.0, 0.0]], dtype=float),
                "rgbd": np.array([[1.0, 1.0, 0.0]], dtype=float),
            }
            self.last_collision_snapshot_metadata = {}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            # One tracking request precedes the simulated TF race.  A second
            # nonzero request proves that the controller resumed afterward.
            x = 1.0 if client.nonzero_count >= 2 else 0.0
            return (x, 0.0, 0.0), {}

        def collision_guard(self, *_args):
            if client.nonzero_count == 1 and self.availability_lapses < 4:
                self.availability_lapses += 1
                self.last_collision_guard = {
                    "state": "UNKNOWN",
                    "reason": "MID-360 exact-time TF awaits one newer transform",
                    "condition_kind": "TRANSIENT_AVAILABILITY",
                    "recoverable": True,
                    "source": "mid360",
                }
                raise module.CollisionGuardAvailabilityRecheck(
                    "MID-360 exact-time TF awaits one newer transform"
                )
            self.last_collision_guard = {
                "state": "CLEAR",
                "condition_kind": "CLEAR",
                "recoverable": False,
                "sources": {},
            }
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(
        module, "plan_raw_cloud_detour", lambda *_args, **_kwargs: clear_result
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = FakeSource()
    trace = {"samples": [], "fsm_samples": []}
    result = module.execute_raw_guarded_reviewed_path(
        client,
        source,
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        5.0,
        trace,
        direct_route=True,
        monotonic=clock,
        sleep=clock.advance,
    )

    assert result["status"] == "success"
    assert source.availability_lapses == 4
    assert len(trace["raw_availability_holds"]) == 4
    assert all(
        event["condition_kind"] == "TRANSIENT_AVAILABILITY"
        and event["recoverable"] is True
        for event in trace["raw_availability_holds"]
    )
    assert any(
        sample["phase"] == "RAW_CLEAR_CONFIRMING"
        for sample in trace["samples"]
    )
    nonzero_indices = [
        index
        for index, command in enumerate(client.commands)
        if abs(command[0]) > 1.0e-9 or abs(command[2]) > 1.0e-9
    ]
    assert len(nonzero_indices) >= 2
    assert any(
        client.commands[index][:3] == (0.0, 0.0, 0.0)
        for index in range(nonzero_indices[0] + 1, nonzero_indices[1])
    )
    assert (
        trace["execution_authority"]["raw_availability_lapse_policy"]
        == "zero_hold_reacquire"
    )
    assert trace["execution_authority"]["raw_hard_contract_policy"] == "abort"


def test_runtime_odom_lapse_holds_zero_requalifies_rebuilds_and_resumes(
    monkeypatch,
):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)
    _allow_scripted_pose_teleports(module, monkeypatch)
    # Put the stopped-hold deadline between the third and fourth fresh
    # callbacks.  The fourth callback completes the required fresh window and
    # must win over a deadline crossed on that same control cycle.
    monkeypatch.setattr(module, "ODOM_REACQUIRE_ABORT_SECONDS", 0.275)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def nonzero_count(self):
            return sum(any(abs(value) > 1.0e-9 for value in command[:3]) for command in self.commands)

    clock = Clock()
    client = FakeClient()
    clear_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="direct raw corridor is clear",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (1.0, 0.0)),
        path_base_xy=((0.0, 0.0), (1.0, 0.0)),
        clusters=(),
        evidence={"test": "odom-recovery", "terminal_local_path": True},
        evidence_digest="7" * 64,
    )

    class FakeSource:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.lapse_calls = 0
            self.qualification_calls = 0
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.last_collision_points_base = {
                "mid360": np.array([[1.0, 1.0, 0.0]], dtype=float),
                "rgbd": np.array([[1.0, 1.0, 0.0]], dtype=float),
            }
            self.last_collision_snapshot_metadata = {}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, now):
            if client.nonzero_count == 0:
                return (0.0, 0.0, 0.0), {}
            if self.lapse_calls < 3:
                self.lapse_calls += 1
                observation = _odom_observation(
                    10, 50.0, now_s=now, receive_age=0.21, header_age=0.31
                )
                raise module.OdomAvailabilityRecheck(
                    "normalized odometry temporarily stale", observation
                )
            if self.qualification_calls < 4:
                self.qualification_calls += 1
                observation = _odom_observation(
                    10 + self.qualification_calls,
                    50.0 + 0.1 * self.qualification_calls,
                    now_s=now,
                )
                return (0.0, 0.0, 0.0), observation
            if client.nonzero_count >= 2:
                return (1.0, 0.0, 0.0), {}
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args):
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(
        module, "plan_raw_cloud_detour", lambda *_args, **_kwargs: clear_result
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = FakeSource()
    trace = {"samples": [], "fsm_samples": []}
    result = module.execute_raw_guarded_reviewed_path(
        client,
        source,
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        8.0,
        trace,
        direct_route=True,
        monotonic=clock,
        sleep=clock.advance,
    )

    assert result["status"] == "success"
    assert source.lapse_calls == 3
    assert source.qualification_calls == 4
    assert len(trace["odom_reacquisitions"]) == 1
    assert trace["odom_reacquisitions"][0]["zero_switch_cycle"] is True
    assert trace["odom_reacquisitions"][0]["route_rebuild_required"] is True
    assert (
        trace["odom_reacquisitions"][0]["hold_elapsed_s"]
        > module.ODOM_REACQUIRE_ABORT_SECONDS
    )
    assert any(
        sample["phase"] == "ODOM_REACQUIRE_QUALIFIED_ZERO"
        for sample in trace["samples"]
    )
    nonzero_indices = [
        index
        for index, command in enumerate(client.commands)
        if any(abs(value) > 1.0e-9 for value in command[:3])
    ]
    assert len(nonzero_indices) >= 2
    assert all(
        client.commands[index][:3] == (0.0, 0.0, 0.0)
        for index in range(nonzero_indices[0] + 1, nonzero_indices[1])
    )


def test_runtime_odom_no_advance_holds_zero_then_aborts(monkeypatch):
    module = load_module()

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def has_nonzero(self):
            return any(
                any(abs(value) > 1.0e-9 for value in command[:3])
                for command in self.commands
            )

    clock = Clock()
    client = FakeClient()
    clear_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="direct raw corridor is clear",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (1.0, 0.0)),
        path_base_xy=((0.0, 0.0), (1.0, 0.0)),
        clusters=(),
        evidence={"test": "odom-silence", "terminal_local_path": True},
        evidence_digest="8" * 64,
    )

    class FakeSource:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.last_collision_points_base = {
                "mid360": np.array([[1.0, 1.0, 0.0]], dtype=float),
                "rgbd": np.array([[1.0, 1.0, 0.0]], dtype=float),
            }
            self.last_collision_snapshot_metadata = {}

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, now):
            if not client.has_nonzero:
                return (0.0, 0.0, 0.0), {}
            observation = _odom_observation(
                20, 60.0, now_s=now, receive_age=0.21, header_age=0.31
            )
            raise module.OdomAvailabilityRecheck(
                "normalized odometry stopped advancing", observation
            )

        def collision_guard(self, *_args):
            return {"state": "CLEAR", "sources": {}}

        def publish_runtime_path(self, _points):
            return None

    monkeypatch.setattr(
        module, "plan_raw_cloud_detour", lambda *_args, **_kwargs: clear_result
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    trace = {"samples": [], "fsm_samples": []}
    with pytest.raises(module.SafetyAbort, match="did not advance"):
        module.execute_raw_guarded_reviewed_path(
            client,
            FakeSource(),
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            8.0,
            trace,
            direct_route=True,
            monotonic=clock,
            sleep=clock.advance,
        )

    first_nonzero = next(
        index
        for index, command in enumerate(client.commands)
        if any(abs(value) > 1.0e-9 for value in command[:3])
    )
    assert all(
        command[:3] == (0.0, 0.0, 0.0)
        for command in client.commands[first_nonzero + 1 :]
    )
    assert trace["odom_reacquire_holds"]
    assert trace["odom_reacquire_holds"][-1]["no_advance_elapsed_s"] > 3.0


def test_hard_collision_contract_error_is_not_retried_at_initial_gate():
    module = load_module()

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    class HardFailureSource:
        path_points = ((0.0, 0.0), (0.5, 0.0))

        def __init__(self):
            self.last_collision_guard = {}

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args):
            self.last_collision_guard = {
                "state": "ERROR",
                "reason": "raw endpoint has the wrong message type",
                "condition_kind": "HARD_CONTRACT",
                "recoverable": False,
            }
            raise module.SafetyAbort(
                "local collision guard unavailable: raw endpoint has the wrong "
                "message type"
            )

    clock = Clock()
    with pytest.raises(module.SafetyAbort, match="wrong message type"):
        module.execute_raw_guarded_reviewed_path(
            object(),
            HardFailureSource(),
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            5.0,
            {"samples": []},
            monotonic=clock,
            sleep=clock.advance,
        )

    assert clock.now_s == pytest.approx(0.05)


def _raw_box(center_x, center_y, *, length=0.18, width=0.18):
    # Live collision clouds are transformed into base_footprint, whose Z=0
    # is the initial MID-360 plane rather than the floor.  Express these test
    # samples at physical heights above the qualified navigation floor.
    floor_z = -1.20578
    return np.array(
        [
            (x, y, floor_z + height_above_floor)
            for x in np.linspace(center_x - length / 2, center_x + length / 2, 4)
            for y in np.linspace(center_y - width / 2, center_y + width / 2, 4)
            for height_above_floor in (0.15, 0.75, 1.10)
        ],
        dtype=float,
    )


def _two_raw_sources(*obstacles):
    floor = np.array([[0.2, 0.0, -1.20578]], dtype=float)
    points = np.vstack((floor, *obstacles))
    return {"mid360": points.copy(), "rgbd": points.copy()}


def test_raw_path_switch_qualifies_material_class_then_refreshes_continuously():
    module = load_module()
    result = module.plan_raw_cloud_detour(
        _two_raw_sources(_raw_box(0.82, 0.0)),
        (2.0, 0.0),
        footprint=module.G1_COLLISION_FOOTPRINT,
        config=module.G1_RAW_CLOUD_DETOUR_CONFIG,
    )
    assert result.status == module.RAW_PATH_DETOUR
    state = module.RawPathSwitchState()

    assert state.observe(result, 1.0) == (False, True, False)
    assert state.observe(result, 1.21) == (True, True, True)
    # The switch state recognizes the same class. The live controller keeps an
    # installed DETOUR fixed in map coordinates until a stopped refresh.
    assert state.observe(result, 1.41) == (True, False, False)

    map_path = module._raw_path_to_map(
        (1.0, 2.0, math.pi / 2),
        (1.0, 4.0, 0.0),
        result,
    )
    assert map_path[0] == pytest.approx((1.0, 2.0))
    assert map_path[-1] == pytest.approx((1.0, 3.5))
    assert map_path[-1] != pytest.approx((1.0, 4.0))
    assert any(abs(point[0] - 1.0) > 0.1 for point in map_path[1:-1])


def test_blocked_revokes_old_raw_path_before_clear_can_resume():
    module = load_module()
    clear = module.plan_raw_cloud_detour(
        _two_raw_sources(),
        (1.0, 0.0),
        footprint=module.G1_COLLISION_FOOTPRINT,
        config=module.G1_RAW_CLOUD_DETOUR_CONFIG,
    )
    blocked = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason="test obstacle blocks every bounded corridor",
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={"terminal_local_path": False},
        evidence_digest="0" * 64,
    )
    state = module.RawPathSwitchState()

    assert state.observe(clear, 1.0) == (False, True, False)
    assert state.observe(clear, 1.21) == (True, True, True)
    assert state.observe(blocked, 1.41) == (False, True, False)
    # One clear sample after BLOCKED cannot reactivate the old class.
    assert state.observe(clear, 1.61) == (False, True, False)
    assert state.observe(clear, 1.82) == (True, True, True)


def test_raw_path_qualification_requires_both_sensor_frames_to_advance():
    module = load_module()
    clear = module.plan_raw_cloud_detour(
        _two_raw_sources(),
        (1.0, 0.0),
        footprint=module.G1_COLLISION_FOOTPRINT,
        config=module.G1_RAW_CLOUD_DETOUR_CONFIG,
    )
    state = module.RawPathSwitchState()

    assert state.observe(clear, 1.0, source_stamps=(10, 20)) == (
        False,
        True,
        False,
    )
    # Wall time and a newer MID-360 frame are insufficient while RGB-D is the
    # same physical observation.
    assert state.observe(clear, 1.21, source_stamps=(11, 20)) == (
        False,
        True,
        False,
    )
    # Once both sources advanced, the second observation can qualify.
    assert state.observe(clear, 1.22, source_stamps=(11, 21)) == (
        True,
        True,
        True,
    )


def test_raw_path_qualification_uses_exact_middle_gap_candidate_identity():
    module = load_module()

    def middle(candidate_name):
        return module.RawCloudDetourResult(
            status=module.RAW_PATH_DETOUR,
            reason=f"test {candidate_name}",
            selected_side="LEFT",
            waypoints_base_xy=((0.5, 0.2), (1.5, 0.2)),
            path_base_xy=((0.0, 0.0), (0.5, 0.2), (1.5, 0.2)),
            clusters=(),
            evidence={
                "terminal_local_path": False,
                "selected_candidate_name": candidate_name,
            },
            evidence_digest=candidate_name,
        )

    first = middle("MIDDLE_GAP_001")
    second = middle("MIDDLE_GAP_002")
    state = module.RawPathSwitchState()

    assert state.observe(first, 1.0) == (False, True, False)
    # Same side and status are insufficient: a different observed opening is
    # a different material route and starts its own stopped qualification.
    assert state.observe(second, 1.21) == (False, True, False)
    assert state.observe(second, 1.42) == (True, True, True)


def test_pending_nonblocked_route_change_keeps_active_route_until_persistent():
    module = load_module()
    clear = module.plan_raw_cloud_detour(
        _two_raw_sources(),
        (1.0, 0.0),
        footprint=module.G1_COLLISION_FOOTPRINT,
        config=module.G1_RAW_CLOUD_DETOUR_CONFIG,
    )
    detour = module.plan_raw_cloud_detour(
        _two_raw_sources(_raw_box(0.82, 0.0)),
        (2.0, 0.0),
        footprint=module.G1_COLLISION_FOOTPRINT,
        config=module.G1_RAW_CLOUD_DETOUR_CONFIG,
    )
    assert clear.status == module.RAW_PATH_CLEAR_DIRECT
    assert detour.status == module.RAW_PATH_DETOUR
    state = module.RawPathSwitchState()
    assert state.observe(clear, 1.0, source_stamps=(10, 20)) == (
        False,
        True,
        False,
    )
    assert state.observe(clear, 1.21, source_stamps=(11, 21)) == (
        True,
        True,
        True,
    )

    # Three newer independent alternative observations over less than one
    # second do not interrupt the still-guarded incumbent.
    assert state.observe(detour, 1.40, source_stamps=(12, 22)) == (
        False,
        False,
        False,
    )
    assert state.observe(detour, 1.75, source_stamps=(13, 23)) == (
        False,
        False,
        False,
    )
    assert state.observe(detour, 2.05, source_stamps=(14, 24)) == (
        False,
        False,
        False,
    )
    assert state.observe(detour, 2.41, source_stamps=(15, 25)) == (
        True,
        True,
        True,
    )


def test_collision_snapshot_is_frozen_and_shared_with_guard():
    module = load_module()
    original = np.array([[0.8, 0.1, 0.4]], dtype=float)
    frozen = original.copy()
    frozen.setflags(write=False)
    snapshot = module.QualifiedCollisionSnapshot(
        acquired_at_s=2.0,
        odom_stamp_ns=17,
        points_by_source={"mid360": frozen, "rgbd": frozen},
        source_metadata={},
        identity="a" * 64,
    )

    class Source:
        def __init__(self):
            self.evaluated = None

        def acquire_collision_snapshot(self, _now):
            return snapshot

        def evaluate_collision_snapshot(self, value, *_args):
            self.evaluated = value
            return {"state": "CLEAR", "snapshot_identity": value.identity}

    source = Source()
    acquired = module._compat_collision_snapshot(source, 2.0)
    original[0, 0] = 99.0
    assert acquired.points_by_source["mid360"][0, 0] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        acquired.points_by_source["mid360"][0, 0] = 1.0
    decision = module._evaluate_compat_collision_snapshot(
        source, acquired, 2.05, 0.1, 0.0, 0.0, 0.0
    )
    assert source.evaluated is acquired
    assert decision["snapshot_identity"] == acquired.identity
    with pytest.raises(
        module.CollisionGuardAvailabilityRecheck, match="aged 0.201 s"
    ):
        module._require_collision_snapshot_command_age(source, acquired, 2.201)


def test_command_boundary_refresh_replaces_only_an_aging_guard_snapshot():
    module = load_module()

    def snapshot(acquired_at, identity):
        points = np.array([[0.8, 0.1, 0.4]], dtype=float)
        points.setflags(write=False)
        return module.QualifiedCollisionSnapshot(
            acquired_at_s=float(acquired_at),
            odom_stamp_ns=int(round(acquired_at * 1000.0)),
            points_by_source={"mid360": points, "rgbd": points},
            source_metadata={},
            identity=identity,
        )

    original = snapshot(2.0, "original")

    class Source:
        def __init__(self):
            self.acquire_calls = []

        def acquire_collision_snapshot(self, now):
            self.acquire_calls.append(now)
            return snapshot(now, f"refresh-{len(self.acquire_calls)}")

    source = Source()
    retained, evidence = module._refresh_collision_snapshot_for_command(
        source,
        original,
        2.09,
    )
    assert retained is original
    assert evidence is None
    assert source.acquire_calls == []

    refreshed, evidence = module._refresh_collision_snapshot_for_command(
        source,
        original,
        2.101,
    )
    assert refreshed is not original
    assert refreshed.identity == "refresh-1"
    assert source.acquire_calls == [pytest.approx(2.101)]
    assert evidence == {
        "reason": "preserve_exact_time_authority_before_final_command_guard",
        "refresh_threshold_s": pytest.approx(0.10),
        "maximum_command_age_s": pytest.approx(0.20),
        "prior_snapshot_identity": "original",
        "prior_snapshot_age_s": pytest.approx(0.101),
        "refreshed_snapshot_identity": "refresh-1",
        "refreshed_snapshot_age_s": pytest.approx(0.0),
        "same_sensor_join_identity": False,
    }


def test_command_boundary_refresh_preserves_fail_closed_acquisition():
    module = load_module()
    points = np.array([[0.8, 0.1, 0.4]], dtype=float)
    points.setflags(write=False)
    original = module.QualifiedCollisionSnapshot(
        acquired_at_s=2.0,
        odom_stamp_ns=17,
        points_by_source={"mid360": points, "rgbd": points},
        source_metadata={},
        identity="original",
    )

    class Source:
        def acquire_collision_snapshot(self, _now):
            raise module.CollisionGuardAvailabilityRecheck(
                "new exact-time join unavailable"
            )

    with pytest.raises(
        module.CollisionGuardAvailabilityRecheck,
        match="new exact-time join unavailable",
    ):
        module._refresh_collision_snapshot_for_command(Source(), original, 2.15)


@pytest.mark.parametrize(
    ("vx", "vy", "omega", "previous_vx", "previous_vy", "previous_omega", "expected_clearance"),
    [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01),
        (0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01),
        (0.0, 0.0, 0.18, 0.0, 0.0, 0.0, 0.11),
        (0.0, 0.0, 0.0, 0.0, 0.0, -0.18, 0.11),
        (0.08, 0.0, 0.18, 0.0, 0.0, 0.0, 0.01),
        (0.08, 0.04, 0.18, 0.0, 0.0, 0.0, 0.01),
        (0.0, 0.0, 0.0, -0.08, 0.0, -0.18, 0.01),
    ],
)
def test_live_command_guard_enforces_rotation_residual_clearance(
    monkeypatch,
    vx,
    vy,
    omega,
    previous_vx,
    previous_vy,
    previous_omega,
    expected_clearance,
):
    module = load_module()
    observed = []

    def fake_evaluate(points, **kwargs):
        observed.append((points, kwargs))
        return SimpleNamespace(
            state="CLEAR",
            reason="test clear",
            nearest_clearance_m=0.20,
            blocking_source=None,
            blocking_point_base_xyz=None,
            corridor_pose_count=2,
            geometry_evidence={"source_support_qualification": {}},
        )

    monkeypatch.setattr(module, "evaluate_swept_footprint", fake_evaluate)
    source = module.NavigationSource.__new__(module.NavigationSource)
    source.last_collision_guard = {}
    points = np.array([[2.0, 2.0, -0.50]], dtype=float)
    snapshot = module.QualifiedCollisionSnapshot(
        acquired_at_s=1.0,
        odom_stamp_ns=10,
        points_by_source={"mid360": points, "rgbd": points},
        source_metadata={},
        identity="c" * 64,
    )

    result = source.evaluate_collision_snapshot(
        snapshot,
        vx,
        omega,
        previous_vx,
        previous_omega,
        vy_mps=vy,
        previous_vy_mps=previous_vy,
    )

    assert observed[0][1]["required_clearance_m"] == pytest.approx(
        expected_clearance
    )
    assert result["required_residual_clearance_m"] == pytest.approx(
        expected_clearance
    )


def test_same_side_detour_is_not_reanchored_while_moving(monkeypatch):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    clock = Clock()
    result = module.RawCloudDetourResult(
        status=module.RAW_PATH_DETOUR,
        reason="test left detour",
        selected_side="LEFT",
        waypoints_base_xy=((0.6, 0.4), (1.5, 0.4)),
        path_base_xy=((0.0, 0.0), (0.6, 0.4), (1.5, 0.4)),
        clusters=(),
        evidence={"terminal_local_path": False},
        evidence_digest="b" * 64,
    )

    class Client:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

    class Source:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.last_collision_points_base = _two_raw_sources()
            self.last_collision_snapshot_metadata = {}
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args, **_kwargs):
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(
        module, "plan_raw_cloud_detour", lambda *_args, **_kwargs: result
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = Source()
    trace = {"samples": [], "fsm_samples": []}
    with pytest.raises(module.SafetyAbort, match="mission timeout"):
        module.execute_raw_guarded_reviewed_path(
            Client(),
            source,
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            0.9,
            trace,
            direct_route=True,
            monotonic=clock,
            sleep=clock.advance,
        )
    detour_updates = [
        update for update in trace["path_updates"] if update["status"] == "DETOUR"
    ]
    assert len(detour_updates) == 1
    assert len(source.published_paths) == 1


def _run_middle_gap_commitment_scenario(
    monkeypatch,
    *,
    guard_veto=False,
    horizon_stop=False,
    ordinary_detour=False,
    clear_then_detour=False,
):
    module = load_module()

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    clock = Clock()
    candidate_name = "LEFT" if ordinary_detour else "MIDDLE_GAP_001"
    middle_evidence = {
        "classification": module.RAW_PATH_DETOUR,
        "terminal_local_path": False,
        "selected_candidate_name": candidate_name,
        "stable_detour": {},
    }
    if not ordinary_detour:
        middle_evidence["selected_middle_gap"] = {
            "gap_id": "MIDDLE_GAP_001",
            "raw_width_m": 1.20,
            "required_width_m": 0.65,
            "certification_uses_all_support_qualified_raw_points": True,
        }
    middle = module.RawCloudDetourResult(
        status=module.RAW_PATH_DETOUR,
        reason="exact middle gap is clear in controller integration test",
        selected_side="LEFT",
        waypoints_base_xy=((0.70, 0.15), (1.50, 0.15)),
        path_base_xy=((0.0, 0.0), (0.70, 0.15), (1.50, 0.15)),
        clusters=(),
        evidence=middle_evidence,
        evidence_digest="8" * 64,
    )
    clear = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="advisory direct classification flicker",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (1.50, 0.0)),
        path_base_xy=((0.0, 0.0), (1.50, 0.0)),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_CLEAR_DIRECT,
            "terminal_local_path": False,
            "stable_detour": {},
        },
        evidence_digest="9" * 64,
    )
    blocked = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason="advisory long-horizon corridors flickered blocked",
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_BLOCKED,
            "terminal_local_path": False,
            "stable_detour": {},
        },
        evidence_digest="a" * 64,
    )

    class Client:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

    client = Client()

    class StablePlanner:
        def __init__(self):
            self.call_command_indices = []

        def plan(self, *_args, **_kwargs):
            self.call_command_indices.append(len(client.commands))
            sequence = (
                (clear, clear, middle, middle, middle, middle, middle)
                if clear_then_detour
                else (middle, middle, clear, blocked)
            )
            index = min(len(self.call_command_indices) - 1, len(sequence) - 1)
            return sequence[index]

    class RecoveryPlanner:
        latched_side = "LEFT"

        def __init__(self):
            self.plan_calls = 0

        def lease_active(self, _now):
            return False

        def retire_active_primitive(self, **_kwargs):
            return None

        def reset(self):
            return None

        def plan(self, *_args, **_kwargs):
            self.plan_calls += 1
            return module.ActiveRecoveryDecision(
                state=module.ACTIVE_RECOVERY_BLOCKED,
                reason="test recovery remains stopped",
                selected=None,
                candidates=(),
                evidence={"classification": module.ACTIVE_RECOVERY_BLOCKED},
                evidence_digest="b" * 64,
            )

    stable_planner = StablePlanner()
    recovery_planner = RecoveryPlanner()

    class Source:
        def __init__(self):
            floor = np.array([[0.5, 0.8, -1.20578]], dtype=float)
            floor.setflags(write=False)
            self.points = {"mid360": floor, "rgbd": floor}
            self.path_points = module.direct_route_points(
                (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)
            )
            self.path_planned_from = (0.0, 0.0, 0.0)
            self.path_version = 1
            self.path_received_at = 0.0
            self.plan_pending = False
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.published_paths = []
            self.snapshot_sequence = 0
            self.nonzero_guard_attempts = 0
            self.veto_command_index = None
            self.veto_guard_arguments = None

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            return (0.0, 0.0, 0.0), {}

        def acquire_collision_snapshot(self, now):
            self.snapshot_sequence += 1
            return module.QualifiedCollisionSnapshot(
                acquired_at_s=float(now),
                odom_stamp_ns=self.snapshot_sequence,
                points_by_source=self.points,
                source_metadata={},
                identity=f"middle-gap-snapshot-{self.snapshot_sequence}",
            )

        def evaluate_collision_snapshot(
            self,
            _snapshot,
            vx,
            omega,
            previous_vx,
            previous_omega,
            *,
            vy_mps=0.0,
            previous_vy_mps=0.0,
        ):
            if any(abs(value) > 1.0e-9 for value in (vx, vy_mps, omega)):
                self.nonzero_guard_attempts += 1
                if guard_veto and self.nonzero_guard_attempts == 2:
                    self.veto_command_index = len(client.commands)
                    self.veto_guard_arguments = (
                        vx,
                        vy_mps,
                        omega,
                        previous_vx,
                        previous_vy_mps,
                        previous_omega,
                    )
                    self.last_collision_guard = {
                        "state": "BLOCKED",
                        "reason": "test exact-time swept-volume veto",
                        "condition_kind": "COLLISION",
                        "recoverable": True,
                        "sources": {},
                    }
                    raise module.CollisionGuardRecheck(
                        "test exact-time swept-volume veto"
                    )
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    tracked_paths = []

    def fixed_tracking_command(_pose, _goal, path, **_kwargs):
        # Route-entry qualification calls the same pure helper on a proposed
        # base-frame path.  Record only the path actually installed in the
        # source and consumed by the command tracker.
        if path is source.path_points:
            tracked_paths.append(tuple(path))
        return module.TrackingCommand(
            mode=(
                "horizon_stop"
                if horizon_stop and len(stable_planner.call_command_indices) >= 3
                else "track"
            ),
            vx_mps=(
                0.0
                if horizon_stop and len(stable_planner.call_command_indices) >= 3
                else 0.08
            ),
            vy_mps=0.0,
            omega_rad_s=0.02,
            heading_error_rad=0.0,
            goal_distance_m=2.0,
            remaining_path_m=1.0,
            cross_track_m=0.0,
            lookahead=tuple(path[-1]),
        )

    monkeypatch.setattr(
        module, "StableRawCloudDetourPlanner", lambda *_args, **_kwargs: stable_planner
    )
    monkeypatch.setattr(
        module,
        "ActiveLocalRecoveryPlanner",
        lambda *_args, **_kwargs: recovery_planner,
    )
    monkeypatch.setattr(module, "tracking_command", fixed_tracking_command)
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = Source()
    trace = {"samples": [], "fsm_samples": []}
    with pytest.raises(module.SafetyAbort, match="mission timeout"):
        module.execute_raw_guarded_reviewed_path(
            client,
            source,
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            2.05 if clear_then_detour else 1.15,
            trace,
            direct_route=True,
            monotonic=clock,
            sleep=clock.advance,
        )
    return SimpleNamespace(
        module=module,
        client=client,
        source=source,
        trace=trace,
        stable_planner=stable_planner,
        recovery_planner=recovery_planner,
        tracked_paths=tracked_paths,
    )


def test_middle_gap_commitment_retains_one_map_path_across_route_flicker(
    monkeypatch,
):
    scenario = _run_middle_gap_commitment_scenario(monkeypatch)

    events = scenario.trace["middle_gap_commitments"]
    assert [event["event"] for event in events] == ["armed"]
    assert events[0]["candidate_name"] == "MIDDLE_GAP_001"
    assert len(scenario.source.published_paths) == 1
    committed_path = scenario.source.published_paths[0]
    assert scenario.tracked_paths
    assert all(path == committed_path for path in scenario.tracked_paths)
    retained = [
        decision
        for decision in scenario.trace["raw_path_decisions"]
        if decision["middle_gap_commitment_retained"]
    ]
    assert [decision["status"] for decision in retained] == [
        scenario.module.RAW_PATH_CLEAR_DIRECT,
        scenario.module.RAW_PATH_BLOCKED,
    ]
    assert all(
        not decision["installed"]
        and not decision["hold_zero"]
        and not decision["material_switch"]
        for decision in retained
    )
    assert scenario.recovery_planner.plan_calls == 0
    assert all(
        any(abs(value) > 1.0e-9 for value in command[:3])
        for command in (
            scenario.client.commands[index]
            for index in scenario.stable_planner.call_command_indices[2:4]
        )
    )


def test_ordinary_detour_commitment_retains_one_map_path_across_route_flicker(
    monkeypatch,
):
    scenario = _run_middle_gap_commitment_scenario(
        monkeypatch, ordinary_detour=True
    )

    events = scenario.trace["raw_prefix_commitments"]
    assert [event["event"] for event in events] == ["armed"]
    assert events[0]["candidate_name"] == "LEFT"
    assert "middle_gap_commitments" not in scenario.trace
    assert len(scenario.source.published_paths) == 1
    committed_path = scenario.source.published_paths[0]
    assert scenario.tracked_paths
    assert all(path == committed_path for path in scenario.tracked_paths)
    retained = [
        decision
        for decision in scenario.trace["raw_path_decisions"]
        if decision["raw_prefix_commitment_retained"]
    ]
    assert [decision["status"] for decision in retained] == [
        scenario.module.RAW_PATH_CLEAR_DIRECT,
        scenario.module.RAW_PATH_BLOCKED,
    ]
    assert all(
        not decision["installed"]
        and not decision["hold_zero"]
        and not decision["material_switch"]
        for decision in retained
    )
    assert scenario.recovery_planner.plan_calls == 0
    assert all(
        any(abs(value) > 1.0e-9 for value in command[:3])
        for command in (
            scenario.client.commands[index]
            for index in scenario.stable_planner.call_command_indices[2:4]
        )
    )


def test_committed_clear_prefix_allows_persistent_detour_upgrade(monkeypatch):
    scenario = _run_middle_gap_commitment_scenario(
        monkeypatch,
        ordinary_detour=True,
        clear_then_detour=True,
    )

    events = scenario.trace["raw_prefix_commitments"]
    assert [event["event"] for event in events] == [
        "armed",
        "revoked",
        "armed",
    ]
    assert "persistent detour replaced clear" in events[1]["reason"]
    assert [update["status"] for update in scenario.trace["path_updates"]] == [
        scenario.module.RAW_PATH_CLEAR_DIRECT,
        scenario.module.RAW_PATH_DETOUR,
    ]
    pending = [
        decision
        for decision in scenario.trace["raw_path_decisions"]
        if decision["detour_upgrade_pending"]
    ]
    assert len(pending) >= 4
    assert all(not decision["hold_zero"] for decision in pending[:-1])
    assert pending[-1]["material_switch"] is True
    assert scenario.recovery_planner.plan_calls == 0
    assert all(
        any(abs(value) > 1.0e-9 for value in command[:3])
        for command in (
            scenario.client.commands[index]
            for index in scenario.stable_planner.call_command_indices[2:4]
        )
    )


def test_middle_gap_commitment_is_revoked_by_exact_raw_guard_veto(monkeypatch):
    scenario = _run_middle_gap_commitment_scenario(monkeypatch, guard_veto=True)

    events = scenario.trace["middle_gap_commitments"]
    assert [event["event"] for event in events] == ["armed", "revoked"]
    assert "swept-volume guard" in events[-1]["reason"]
    veto_index = scenario.source.veto_command_index
    assert veto_index is not None and veto_index > 0
    assert any(
        abs(value) > 1.0e-9
        for value in scenario.client.commands[veto_index - 1][:3]
    )
    assert scenario.client.commands[veto_index][:3] == (0.0, 0.0, 0.0)
    assert all(
        command[:3] == (0.0, 0.0, 0.0)
        for command in scenario.client.commands[veto_index:]
    )
    assert any(
        abs(value) > 1.0e-9 for value in scenario.source.veto_guard_arguments
    )
    assert scenario.trace["raw_guard_holds"]
    assert len(scenario.source.published_paths) == 1


def test_middle_gap_commitment_releases_at_nonterminal_horizon(monkeypatch):
    scenario = _run_middle_gap_commitment_scenario(
        monkeypatch, horizon_stop=True
    )

    events = scenario.trace["middle_gap_commitments"]
    assert [event["event"] for event in events] == ["armed", "revoked"]
    assert "local horizon" in events[-1]["reason"]
    release_samples = [
        sample
        for sample in scenario.trace["samples"]
        if sample.get("mode") == "horizon_stop"
    ]
    assert release_samples
    assert release_samples[0]["command"]["vx"] == 0.0


def test_direct_controller_installs_raw_detour_before_first_nonzero(monkeypatch):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)
    _allow_scripted_pose_teleports(module, monkeypatch)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    clock = Clock()

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def nonzero_count(self):
            return sum(
                abs(command[0]) > 1.0e-9 or abs(command[2]) > 1.0e-9
                for command in self.commands
            )

    client = FakeClient()

    class FakeSource:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.guard_calls = 0
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.last_collision_points_base = _two_raw_sources(
                # Far enough ahead that the selected detour's first tracker
                # action is translation+yaw, keeping this test focused on
                # install-before-motion rather than bounded rear/turn entry.
                _raw_box(1.20, 0.0)
            )
            self.last_collision_snapshot_metadata = {"test": {"stamp_ns": 1}}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            if client.nonzero_count:
                self.last_collision_points_base = _two_raw_sources()
                return (2.0, 0.0, 0.0), {}
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args, **_kwargs):
            self.guard_calls += 1
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = FakeSource()
    trace = {"samples": [], "fsm_samples": []}
    with pytest.raises(module.SafetyAbort, match="mission timeout"):
        module.execute_raw_guarded_reviewed_path(
            client,
            source,
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            1.0,
            trace,
            direct_route=True,
            monotonic=clock,
            sleep=clock.advance,
        )
    first_nonzero = next(
        index
        for index, command in enumerate(client.commands)
        if abs(command[0]) > 1.0e-9 or abs(command[2]) > 1.0e-9
    )
    assert first_nonzero >= 2
    assert all(
        command[:3] == (0.0, 0.0, 0.0)
        for command in client.commands[:first_nonzero]
    )
    detour_updates = [
        update for update in trace["path_updates"] if update["status"] == "DETOUR"
    ]
    assert detour_updates
    assert detour_updates[0]["selected_side"] == "LEFT"
    assert source.published_paths
    assert any(abs(point[1]) > 0.1 for point in source.published_paths[0])
    assert source.guard_calls >= len(client.commands)
    assert trace["execution_authority"]["costmap_used"] is False


def test_clear_direct_path_stays_map_fixed_until_endpoint_without_nav2(monkeypatch):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    clock = Clock()

    class FakeClient:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def nonzero_count(self):
            return sum(abs(command[0]) > 1.0e-9 for command in self.commands)

    client = FakeClient()

    class FakeSource:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.last_collision_points_base = _two_raw_sources()
            self.last_collision_snapshot_metadata = {}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            x = min(1.0, 0.08 * client.nonzero_count)
            return (x, 0.0, 0.0), {}

        def collision_guard(self, *_args):
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = FakeSource()
    trace = {"samples": [], "fsm_samples": []}
    result = module.execute_raw_guarded_reviewed_path(
        client,
        source,
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        8.0,
        trace,
        direct_route=True,
        monotonic=clock,
        sleep=clock.advance,
    )

    assert result["status"] == "success"
    clear_updates = [
        update
        for update in trace["path_updates"]
        if update["status"] == "CLEAR_DIRECT"
    ]
    assert len(clear_updates) == 1
    assert source.path_version == 2
    assert len(source.published_paths) == 1
    assert clear_updates[0]["planned_from"]["x"] == pytest.approx(0.0)
    assert [event["event"] for event in trace["raw_prefix_commitments"]] == [
        "armed"
    ]


def test_terminal_yaw_is_armed_only_after_checked_translation_endpoint_zero(
    monkeypatch,
):
    module = load_module()
    _disable_startup_observation_sweep(module, monkeypatch)
    _allow_scripted_pose_teleports(module, monkeypatch)

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    class Client:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def translated(self):
            return any(abs(command[0]) > 1.0e-9 for command in self.commands)

        @property
        def yawed(self):
            return any(abs(command[2]) > 1.0e-9 for command in self.commands)

    clock = Clock()
    client = Client()
    terminal_result = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="short direct route is clear",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (0.5, 0.0)),
        path_base_xy=((0.0, 0.0), (0.5, 0.0)),
        clusters=(),
        evidence={"terminal_local_path": True},
        evidence_digest="f" * 64,
    )

    class Source:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (0.5, 0.0, math.pi / 2)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.last_collision_points_base = _two_raw_sources()
            self.last_collision_snapshot_metadata = {}

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            if client.translated:
                yaw = math.pi / 2 if client.yawed else 0.0
                return (0.5, 0.0, yaw), {}
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args):
            return self.last_collision_guard

        def publish_runtime_path(self, _points):
            return None

    terminal_calls = []
    original_tracking_command = module.tracking_command

    def recording_tracking_command(*args, **kwargs):
        terminal_calls.append(
            (bool(kwargs["path_endpoint_is_terminal"]), len(client.commands))
        )
        return original_tracking_command(*args, **kwargs)

    monkeypatch.setattr(module, "tracking_command", recording_tracking_command)
    monkeypatch.setattr(
        module, "plan_raw_cloud_detour", lambda *_args, **_kwargs: terminal_result
    )
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    trace = {"samples": [], "fsm_samples": []}
    result = module.execute_raw_guarded_reviewed_path(
        client,
        Source(),
        (0.0, 0.0, 0.0),
        (0.5, 0.0, math.pi / 2),
        5.0,
        trace,
        direct_route=True,
        monotonic=clock,
        sleep=clock.advance,
    )

    assert result["status"] == "success"
    first_terminal_index = next(
        index for index, (terminal, _count) in enumerate(terminal_calls) if terminal
    )
    assert first_terminal_index > 0
    assert all(not terminal for terminal, _count in terminal_calls[:first_terminal_index])
    command_count_before_terminal = terminal_calls[first_terminal_index][1]
    assert client.commands[command_count_before_terminal - 1][:3] == (0.0, 0.0, 0.0)
    assert any(command[0] > 0.0 for command in client.commands)
    assert any(command[0] == 0.0 and command[2] > 0.0 for command in client.commands)


def test_fused_collision_guard_is_exact_time_and_runs_before_every_rpc():
    module = load_module()
    source = open(module.__file__, encoding="utf-8").read()
    execute_source = source.split(
        "def execute_raw_guarded_reviewed_path", 1
    )[1].split("def build_parser", 1)[0]
    command_refresh_at = execute_source.rindex(
        "_refresh_collision_snapshot_for_command("
    )
    guard_at = execute_source.rindex("_evaluate_compat_collision_snapshot(")
    post_guard_age_at = execute_source.rindex(
        "_require_collision_snapshot_command_age("
    )
    rpc_at = execute_source.rindex("client.SetVelocity(")
    assert command_refresh_at < guard_at < post_guard_age_at < rpc_at
    assert '"command_boundary_snapshot_refreshes"' in execute_source
    assert "lookup_transform_full(" in source
    assert "Time.from_msg(message.header.stamp)" in source
    assert "Time()" not in source.split("def acquire_collision_snapshot", 1)[1].split(
        "def evaluate_collision_snapshot", 1
    )[0]
    assert "ReliabilityPolicy.BEST_EFFORT" in source
    assert "--require-fused-obstacle-guard" in source
    assert "for message, received_at in reversed(history):" in source
    assert "freshest transformable exact cross-time sample" in source
    assert "except CollisionGuardRecheck as error:" in execute_source
    assert 'send_zero("raw collision guard hold")' in execute_source


def test_blocked_long_route_can_issue_raw_guarded_lateral_recovery(monkeypatch):
    module = load_module()

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    clock = Clock()
    blocked = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason="complete local corridors blocked in integration test",
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={"terminal_local_path": False, "stable_detour": {}},
        evidence_digest="1" * 64,
    )
    primitive = module.RecoveryPrimitive(
        name="LATERAL_LEFT",
        vx_mps=0.0,
        vy_mps=0.10,
        omega_rad_s=0.0,
        duration_s=0.50,
        predicted_base_poses=((0.0, 0.0, 0.0), (0.0, 0.05, 0.0)),
        path_base_xy=((0.0, 0.0), (0.0, 0.05)),
        clear=True,
        reason="clear test lateral sweep",
        nearest_clearance_m=0.25,
        blocking_source=None,
        blocking_point_base_xyz=None,
        goal_progress_m=-0.001,
        evaluated_pose_count=2,
    )
    decision = module.ActiveRecoveryDecision(
        state="LATERAL_LEFT",
        reason="test active lateral recovery",
        selected=primitive,
        candidates=(primitive,),
        evidence={"classification": "LATERAL_LEFT"},
        evidence_digest="2" * 64,
    )

    class StablePlanner:
        def __init__(self, *_args, **_kwargs):
            pass

        def plan(self, *_args, **_kwargs):
            return blocked

    class RecoveryPlanner:
        latched_side = "LEFT"

        def __init__(self, *_args, **_kwargs):
            pass

        def reset(self):
            pass

        def lease_active(self, _now):
            return True

        def plan(self, *_args, **_kwargs):
            return decision

    class Client:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

    class Source:
        path_points = module.direct_route_points(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        )
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            floor = np.array([[0.5, 0.5, -1.20578]], dtype=float)
            self.last_collision_points_base = {
                "mid360": floor.copy(),
                "rgbd": floor.copy(),
            }
            self.last_collision_snapshot_metadata = {}
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            return (0.0, 0.0, 0.0), {}

        def collision_guard(self, *_args, **_kwargs):
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(module, "StableRawCloudDetourPlanner", StablePlanner)
    monkeypatch.setattr(module, "ActiveLocalRecoveryPlanner", RecoveryPlanner)
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    client = Client()
    trace = {"samples": [], "fsm_samples": []}
    with pytest.raises(module.SafetyAbort, match="mission timeout"):
        module.execute_raw_guarded_reviewed_path(
            client,
            Source(),
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            0.45,
            trace,
            direct_route=True,
            monotonic=clock,
            sleep=clock.advance,
        )

    assert any(command[1] > 0.0 for command in client.commands)
    assert any(
        sample.get("phase") == "ACTIVE_PLANAR_RECOVERY"
        and sample["command"]["vy"] > 0.0
        for sample in trace["samples"]
    )
    assert trace["active_recovery_decisions"]
    assert trace["execution_authority"]["global_movement_domain"] == (
        "unrestricted_finite_map_goal"
    )


def _run_recovery_lease_controller_scenario(
    monkeypatch,
    *,
    recovery_state="LATERAL_LEFT",
    primitive_name="LATERAL_LEFT",
    primitive_command=(0.0, 0.10, 0.0),
    legacy_unknown_after_first=False,
    legacy_unknown_reason=None,
    prospective_clear_after_first=False,
    safety_lapse=None,
    recovery_command_drift_per_plan=0.0,
    async_delay_after_first_s=None,
    recovery_lease_duration_s=1.0,
    max_duration_s=0.80,
    shared_recovery_lifecycle=False,
    odometry_jump_after_motion=False,
    expected_abort_reason="mission timeout",
):
    """Run the physical controller boundary with deterministic fake inputs.

    The legacy raw-path planner cannot consume a preceding holonomic recovery
    command.  Its resulting ``UNKNOWN_INPUT`` is deliberately distinct from a
    raw collision veto: the former must not interrupt an independently guarded
    recovery lease, while either real safety lapse must do so immediately.
    """

    module = load_module()

    class Clock:
        def __init__(self):
            self.now_s = 0.0

        def __call__(self):
            return self.now_s

        def advance(self, duration):
            self.now_s += max(0.0, float(duration))

    class Client:
        def __init__(self):
            self.commands = []

        def SetVelocity(self, vx, vy, omega, watchdog):
            self.commands.append((vx, vy, omega, watchdog))
            return 0

        @property
        def has_nonzero(self):
            return any(
                any(abs(value) > 1.0e-9 for value in command[:3])
                for command in self.commands
            )

    clock = Clock()
    client = Client()
    geometric_blocked = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason="complete local corridors geometrically blocked in lease test",
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_BLOCKED,
            "terminal_local_path": False,
            "stable_detour": {},
        },
        evidence_digest="3" * 64,
    )
    compatibility_reason = legacy_unknown_reason or (
        "initial_previous_command vy must be exactly zero"
        if abs(float(primitive_command[1])) > 1.0e-12
        else "initial_previous_mode is not a recognized tracking mode"
    )
    legacy_unknown = module.RawCloudDetourResult(
        status=module.RAW_PATH_BLOCKED,
        reason=compatibility_reason,
        selected_side=None,
        waypoints_base_xy=(),
        path_base_xy=(),
        clusters=(),
        evidence={
            "classification": "UNKNOWN_INPUT",
            "terminal_local_path": False,
            "stable_detour": {},
        },
        evidence_digest="4" * 64,
    )
    transient_clear_direct = module.RawCloudDetourResult(
        status=module.RAW_PATH_CLEAR_DIRECT,
        reason="transient ordinary route-class observation during active lease",
        selected_side=None,
        waypoints_base_xy=((0.0, 0.0), (1.0, 0.0)),
        path_base_xy=((0.0, 0.0), (1.0, 0.0)),
        clusters=(),
        evidence={
            "classification": module.RAW_PATH_CLEAR_DIRECT,
            "terminal_local_path": True,
            "stable_detour": {},
        },
        evidence_digest="7" * 64,
    )
    endpoint = (
        float(primitive_command[0]) * float(recovery_lease_duration_s),
        float(primitive_command[1]) * float(recovery_lease_duration_s),
        float(primitive_command[2]) * float(recovery_lease_duration_s),
    )
    primitive = module.RecoveryPrimitive(
        name=primitive_name,
        vx_mps=float(primitive_command[0]),
        vy_mps=float(primitive_command[1]),
        omega_rad_s=float(primitive_command[2]),
        duration_s=float(recovery_lease_duration_s),
        predicted_base_poses=((0.0, 0.0, 0.0), endpoint),
        path_base_xy=((0.0, 0.0), (endpoint[0], endpoint[1])),
        clear=True,
        reason="same recovery lease remains clear in controller test",
        nearest_clearance_m=0.30,
        blocking_source=None,
        blocking_point_base_xyz=None,
        goal_progress_m=0.0,
        evaluated_pose_count=2,
    )
    clear_decision = module.ActiveRecoveryDecision(
        state=recovery_state,
        reason="fresh raw sweep certifies the recovery lease",
        selected=primitive,
        candidates=(primitive,),
        evidence={"classification": recovery_state},
        evidence_digest="5" * 64,
    )
    compatibility_blocked_decision = module.ActiveRecoveryDecision(
        state=module.ACTIVE_RECOVERY_BLOCKED,
        reason="nominal raw-cloud input contract is invalid",
        selected=None,
        candidates=(),
        evidence={
            "classification": module.ACTIVE_RECOVERY_BLOCKED,
            "nominal_raw_path_status": "UNKNOWN_INPUT",
        },
        evidence_digest="6" * 64,
    )

    class StablePlanner:
        def __init__(self):
            self.call_command_indices = []
            self.call_start_contracts = []

        def plan(self, *_args, **_kwargs):
            self.call_command_indices.append(len(client.commands))
            self.call_start_contracts.append(
                (
                    tuple(_kwargs["initial_previous_command"]),
                    _kwargs["initial_previous_mode"],
                )
            )
            if (
                async_delay_after_first_s is not None
                and len(self.call_command_indices) > 1
            ):
                module.time.sleep(float(async_delay_after_first_s))
            if (
                prospective_clear_after_first
                and len(self.call_command_indices) > 1
            ):
                return transient_clear_direct
            if legacy_unknown_after_first and len(self.call_command_indices) == 2:
                return legacy_unknown
            if legacy_unknown_after_first and len(self.call_command_indices) > 2:
                return transient_clear_direct
            return geometric_blocked

    class RecoveryPlanner:
        latched_side = "LEFT"

        def __init__(self):
            self.plan_calls = 0
            self.reset_calls = 0
            self.lease_until_s = -math.inf

        def lease_active(self, now):
            return float(now) < self.lease_until_s

        def reset(self):
            self.reset_calls += 1
            self.lease_until_s = -math.inf

        def plan(self, *_args, **kwargs):
            self.plan_calls += 1
            nominal = kwargs.get("nominal_result")
            if (
                nominal is not None
                and nominal.evidence.get("classification") == "UNKNOWN_INPUT"
            ):
                known_legacy_reasons = {
                    "initial_previous_command vy must be exactly zero",
                    "initial_previous_mode is not a recognized tracking mode",
                }
                if nominal.reason not in known_legacy_reasons:
                    return compatibility_blocked_decision
                # The full-planar planner recognizes this exact legacy
                # nonholonomic-rollout mismatch and rechecks the same primitive
                # against the new raw snapshot plus previous stopping sweep.
                return clear_decision
            observation_time_s = float(kwargs["observation_time_s"])
            if not self.lease_active(observation_time_s):
                self.lease_until_s = (
                    observation_time_s + float(recovery_lease_duration_s)
                )
            if recovery_command_drift_per_plan:
                drift = float(recovery_command_drift_per_plan) * self.plan_calls
                varied = replace(
                    primitive,
                    vx_mps=(
                        primitive.vx_mps + drift
                        if abs(primitive.vx_mps) > 1.0e-12
                        else primitive.vx_mps
                    ),
                    vy_mps=(
                        primitive.vy_mps + math.copysign(drift, primitive.vy_mps)
                        if abs(primitive.vy_mps) > 1.0e-12
                        else primitive.vy_mps
                    ),
                    omega_rad_s=(
                        primitive.omega_rad_s
                        + math.copysign(drift, primitive.omega_rad_s)
                        if abs(primitive.omega_rad_s) > 1.0e-12
                        else primitive.omega_rad_s
                    ),
                )
                return replace(
                    clear_decision,
                    selected=varied,
                    candidates=(varied,),
                )
            return clear_decision

    lifecycle_events = []

    class SharedRecoveryPlanner(module.ActiveLocalRecoveryPlanner):
        """Fix route choice while exercising the production execution lifecycle."""

        def __init__(self):
            super().__init__(replace(
                module.G1_ACTIVE_LOCAL_RECOVERY_CONFIG,
                startup_observation_sweep_rad=0.0,
                route_commitment_fraction=0.75,
                route_commitment_max_lease_scale=2.0,
            ))

        def observe_execution_context(self, **kwargs):
            result = super().observe_execution_context(**kwargs)
            lifecycle_events.append(("heartbeat", kwargs["observation_time_s"], result))
            return result

        def plan(self, *_args, **kwargs):
            now = kwargs["observation_time_s"]
            reset_reason = self._prepare_context(now, kwargs["current_pose_map"], kwargs["route_identity"])
            if not self.lease_active(now):
                self._activate_primitive(primitive, kwargs["current_pose_map"], now)
            return self._decision(
                recovery_state, "fixed route with production lease lifecycle",
                primitive, (primitive,), nominal_status=module.RAW_PATH_BLOCKED,
                observation_identity=kwargs["observation_identity"],
                reset_reason=reset_reason, source_evidence={},
            )

        def merge_execution_context_from(self, live):
            before = self.lease_deadline_s
            result = super().merge_execution_context_from(live)
            lifecycle_events.append(("merge", before, self.lease_deadline_s, result))
            return result

    stable_planner = StablePlanner()
    recovery_planner = SharedRecoveryPlanner() if shared_recovery_lifecycle else RecoveryPlanner()

    class Source:
        def __init__(self):
            floor = np.array([[0.5, 0.5, -1.20578]], dtype=float)
            self.points = {
                "mid360": floor.copy(),
                "rgbd": floor.copy(),
            }
            self.path_points = module.direct_route_points(
                (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
            )
            self.path_planned_from = (0.0, 0.0, 0.0)
            self.path_version = 1
            self.path_received_at = 0.0
            self.plan_pending = False
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.published_paths = []
            self.snapshot_sequence = 0
            self.raw_vetoed = False
            self.odom_lapsed = False
            self.odom_qualification_sequence = 0

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, now):
            test_pose = (0.60 if odometry_jump_after_motion and client.has_nonzero else 0.0, 0.0, 0.0)
            if safety_lapse == "odom" and client.has_nonzero and not self.odom_lapsed:
                self.odom_lapsed = True
                observation = _odom_observation(
                    50, 100.0, now_s=now, receive_age=0.21, header_age=0.31
                )
                raise module.OdomAvailabilityRecheck(
                    "test odometry reception lapse", observation
                )
            if self.odom_lapsed:
                self.odom_qualification_sequence += 1
                sequence = 50 + self.odom_qualification_sequence
                return test_pose, _odom_observation(
                    sequence,
                    100.0 + 0.1 * self.odom_qualification_sequence,
                    now_s=now,
                )
            if async_delay_after_first_s is not None:
                self.odom_qualification_sequence += 1
                return test_pose, _odom_observation(
                    self.odom_qualification_sequence,
                    100.0 + 0.1 * self.odom_qualification_sequence,
                    now_s=now,
                )
            return test_pose, {}

        def acquire_collision_snapshot(self, now):
            self.snapshot_sequence += 1
            return module.QualifiedCollisionSnapshot(
                acquired_at_s=float(now),
                odom_stamp_ns=self.snapshot_sequence,
                points_by_source=self.points,
                source_metadata={
                    name: {"stamp_ns": self.snapshot_sequence}
                    for name in self.points
                },
                identity=f"lease-snapshot-{self.snapshot_sequence}",
            )

        def evaluate_collision_snapshot(self, *_args, **_kwargs):
            if safety_lapse == "raw" and client.has_nonzero and not self.raw_vetoed:
                self.raw_vetoed = True
                self.last_collision_guard = {
                    "state": "BLOCKED",
                    "reason": "test raw swept-volume veto",
                    "condition_kind": "COLLISION",
                    "recoverable": True,
                    "sources": {},
                }
                raise module.CollisionGuardRecheck("test raw swept-volume veto")
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(tuple(points))

    monkeypatch.setattr(
        module, "StableRawCloudDetourPlanner", lambda *_args, **_kwargs: stable_planner
    )
    monkeypatch.setattr(
        module, "ActiveLocalRecoveryPlanner", lambda *_args, **_kwargs: recovery_planner
    )
    if async_delay_after_first_s is not None:
        # Production enables the worker only for its live source type.  Bind
        # this deterministic source to that name to exercise the same branch.
        monkeypatch.setattr(module, "NavigationSource", Source)
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _client: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_args: None)
    monkeypatch.setattr(
        module.base.planar, "send_zero_burst", lambda *_args, **_kwargs: None
    )

    source = Source()
    trace = {"samples": [], "fsm_samples": []}
    controller_sleep = clock.advance
    if async_delay_after_first_s is not None:

        def controller_sleep(duration):
            clock.advance(duration)
            # Yield real CPU time to the background planner while retaining a
            # deterministic simulated 20 Hz controller clock.
            module.time.sleep(min(0.01, max(0.0, float(duration))))

    with pytest.raises(module.SafetyAbort, match=expected_abort_reason):
        module.execute_raw_guarded_reviewed_path(
            client,
            source,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            max_duration_s,
            trace,
            direct_route=True,
            monotonic=clock,
            sleep=controller_sleep,
        )
    return SimpleNamespace(
        module=module,
        client=client,
        source=source,
        stable_planner=stable_planner,
        recovery_planner=recovery_planner,
        trace=trace,
        expected_command=tuple(float(value) for value in primitive_command),
        lifecycle_events=lifecycle_events,
    )


def test_async_planner_delay_cannot_extend_expired_recovery_lease(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        async_delay_after_first_s=0.20,
        recovery_lease_duration_s=0.45,
        max_duration_s=0.90,
    )

    expirations = scenario.trace["active_recovery_lease_expirations"]
    assert len(expirations) == 1
    expiry = expirations[0]
    assert expiry["selected"] == "LATERAL_LEFT"
    assert expiry["pending_async_plan"] is True
    assert expiry["action"] == "zero_hold_clear_recovery_and_request_replan"
    command_index = expiry["command_count_before_zero"]
    assert any(
        any(abs(value) > 1.0e-9 for value in command[:3])
        for command in scenario.client.commands[:command_index]
    )
    # The very next physical RPC is zero; the command certified by the ended
    # lease is never reused while its replacement remains in flight.
    assert scenario.client.commands[command_index][:3] == (0.0, 0.0, 0.0)
    assert any(
        sample.get("phase") == "RAW_PATH_RECHECK"
        and "recovery lease expired" in sample.get("stop_reason", "")
        for sample in scenario.trace["samples"]
    )
    assert any(
        event.get("outcome") == "worker_shutdown"
        for event in scenario.trace["async_raw_planning"]
    )


def test_live_control_loop_renews_clear_primitive_while_route_worker_is_pending(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch, shared_recovery_lifecycle=True,
        async_delay_after_first_s=0.20, recovery_lease_duration_s=0.45,
        max_duration_s=0.90,
    )
    renewed = [item for item in scenario.trace.get("active_recovery_command_renewals", []) if item["renewed"]]
    assert renewed
    assert all(item["new_deadline_s"] > item["old_deadline_s"] for item in renewed)
    assert all(item["full_current_sweep_required"] for item in renewed)
    assert not scenario.trace.get("active_recovery_lease_expirations")
    heartbeats = [item for item in scenario.lifecycle_events if item[0] == "heartbeat"]
    assert len(heartbeats) >= 12
    assert all(item[2] is None for item in heartbeats)
    assert not scenario.trace.get("recovery_execution_context_resets")
    commands = [command[:3] for command in scenario.client.commands]
    first_motion = next(index for index, command in enumerate(commands) if any(abs(value) > 1e-9 for value in command))
    assert all(any(abs(value) > 1e-9 for value in command) for command in commands[first_motion:-1])


def test_live_accepting_delayed_worker_preserves_independent_lease_renewal(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch, shared_recovery_lifecycle=True,
        primitive_command=(0.0, 0.02, 0.0),
        async_delay_after_first_s=0.04, recovery_lease_duration_s=0.45,
        max_duration_s=0.80,
    )
    merges = [item for item in scenario.lifecycle_events if item[0] == "merge" and item[3]]
    assert merges
    assert any(new_deadline > old_deadline for _, old_deadline, new_deadline, _ in merges), [item.get("discard_reason") for item in scenario.trace["async_raw_planning"] if item.get("outcome") == "discarded"]
    assert all(new_deadline >= old_deadline for _, old_deadline, new_deadline, _ in merges)
    assert any(item["renewed"] for item in scenario.trace["active_recovery_command_renewals"])
    assert not scenario.trace.get("active_recovery_lease_expirations")
    assert not scenario.trace.get("recovery_execution_context_resets")


def test_live_execution_heartbeat_rejects_an_actual_adjacent_pose_jump(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch, shared_recovery_lifecycle=True,
        odometry_jump_after_motion=True,
        expected_abort_reason="recovery execution context invalid: localization discontinuity",
    )
    assert scenario.client.has_nonzero
    resets = scenario.trace["recovery_execution_context_resets"]
    assert len(resets) == 1
    assert "localization discontinuity" in resets[0]["reason"]
    assert scenario.client.commands[-1][:3] == (0.0, 0.0, 0.0)


def test_recovery_to_raw_route_requires_zero_and_newer_observation(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        prospective_clear_after_first=True,
        max_duration_s=0.95,
    )

    decisions = scenario.trace["raw_path_decisions"]
    handoff_index = next(
        index
        for index, decision in enumerate(decisions)
        if decision["stopped_handoff_started"] is True
    )
    handoff = decisions[handoff_index]
    assert handoff["installed"] is False
    assert handoff["hold_zero"] is True
    assert handoff["material_switch"] is True
    assert handoff["planner_start_contract"] == "prospective_stopped_handoff"

    installed = next(
        decision
        for decision in decisions[handoff_index + 1 :]
        if decision["installed"] is True
    )
    assert installed["post_zero_observation_advanced"] is True
    assert installed["planner_start_contract"] == "prospective_stopped_handoff"

    planner_contracts = scenario.stable_planner.call_start_contracts
    assert len(planner_contracts) >= 4
    assert all(
        command == pytest.approx((0.0, 0.0, 0.0)) and mode == "rotate"
        for command, mode in planner_contracts[1:4]
    )

    handoff_call = scenario.stable_planner.call_command_indices[2]
    install_call = scenario.stable_planner.call_command_indices[3]
    assert scenario.client.commands[handoff_call][:3] == (0.0, 0.0, 0.0)
    assert install_call > handoff_call
    assert all(
        command[:3] == (0.0, 0.0, 0.0)
        for command in scenario.client.commands[handoff_call:install_call]
    )
    assert any(
        update["provider"] == "raw_cloud_receding_path"
        for update in scenario.trace["path_updates"]
    )


@pytest.mark.parametrize(
    ("recovery_state", "primitive_name", "primitive_command"),
    [
        ("LATERAL_LEFT", "LATERAL_LEFT", (0.0, 0.10, 0.0)),
        ("ROTATE_TO_OBSERVE", "ROTATE_LEFT", (0.0, 0.0, 0.20)),
    ],
)
def test_recovery_lease_survives_legacy_unknown_input_without_false_zero(
    monkeypatch, recovery_state, primitive_name, primitive_command
):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        recovery_state=recovery_state,
        primitive_name=primitive_name,
        primitive_command=primitive_command,
        legacy_unknown_after_first=True,
        max_duration_s=0.65,
    )

    assert len(scenario.stable_planner.call_command_indices) >= 3
    second_plan_command_index = scenario.stable_planner.call_command_indices[1]
    third_plan_command_index = scenario.stable_planner.call_command_indices[2]
    assert second_plan_command_index < len(scenario.client.commands)
    assert third_plan_command_index < len(scenario.client.commands)
    active_axis = 1 if abs(scenario.expected_command[1]) > 0.0 else 2
    expected_value = scenario.expected_command[active_axis]
    second_value = scenario.client.commands[second_plan_command_index][active_axis]
    third_value = scenario.client.commands[third_plan_command_index][active_axis]
    assert second_value * expected_value > 0.0
    assert third_value * expected_value > 0.0
    assert abs(second_value) <= abs(expected_value)
    assert abs(third_value) >= abs(second_value)
    assert abs(third_value) <= abs(expected_value)
    first_nonzero = next(
        index
        for index, command in enumerate(scenario.client.commands)
        if any(abs(value) > 1.0e-9 for value in command[:3])
    )
    ramp = scenario.client.commands[first_nonzero:]
    assert all(any(abs(value) > 1.0e-9 for value in command[:3]) for command in ramp)
    assert all(
        command[active_axis] * expected_value > 0.0
        and abs(command[active_axis]) <= abs(expected_value) + 1.0e-12
        for command in ramp
    )


def test_same_recovery_maneuver_numeric_refresh_does_not_restart_gait(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        recovery_state="DIRECT",
        primitive_name="DIRECT",
        primitive_command=(0.10, 0.0, 0.0),
        recovery_command_drift_per_plan=0.005,
        max_duration_s=0.80,
    )

    commands = scenario.client.commands
    first_nonzero = next(
        index
        for index, command in enumerate(commands)
        if any(abs(value) > 1.0e-9 for value in command[:3])
    )
    assert all(
        any(abs(value) > 1.0e-9 for value in command[:3])
        for command in commands[first_nonzero:]
    )
    assert len({round(command[0], 6) for command in commands[first_nonzero:]}) >= 2
    material_switches = [
        decision
        for decision in scenario.trace["raw_path_decisions"]
        if decision.get("material_switch") is True
    ]
    assert len(material_switches) == 1


def test_recovery_lease_does_not_override_unrelated_unknown_input(monkeypatch):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        legacy_unknown_after_first=True,
        legacy_unknown_reason="required rgbd raw source is missing",
        max_duration_s=0.50,
    )

    assert len(scenario.stable_planner.call_command_indices) >= 2
    second_plan_command_index = scenario.stable_planner.call_command_indices[1]
    assert scenario.client.commands[second_plan_command_index][:3] == (
        0.0,
        0.0,
        0.0,
    )
    assert scenario.trace["active_recovery_decisions"][-1]["state"] == (
        scenario.module.ACTIVE_RECOVERY_BLOCKED
    )


def test_raw_guard_veto_immediately_zeros_and_requires_fresh_recovery_lease(
    monkeypatch,
):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        safety_lapse="raw",
        max_duration_s=1.20,
    )

    commands = scenario.client.commands
    nonzero_indices = [
        index
        for index, command in enumerate(commands)
        if any(abs(value) > 1.0e-9 for value in command[:3])
    ]
    assert scenario.source.raw_vetoed is True
    assert len(nonzero_indices) >= 2
    first_nonzero = nonzero_indices[0]
    resumed_nonzero = next(index for index in nonzero_indices if index > first_nonzero + 1)
    assert commands[first_nonzero + 1][:3] == (0.0, 0.0, 0.0)
    assert all(
        command[:3] == (0.0, 0.0, 0.0)
        for command in commands[first_nonzero + 1 : resumed_nonzero]
    )
    assert scenario.trace["raw_guard_holds"]
    assert sum(
        decision.get("material_switch") is True
        for decision in scenario.trace["raw_path_decisions"]
    ) >= 2


def test_odom_reacquire_immediately_zeros_and_requires_fresh_recovery_lease(
    monkeypatch,
):
    scenario = _run_recovery_lease_controller_scenario(
        monkeypatch,
        safety_lapse="odom",
        max_duration_s=1.50,
    )

    commands = scenario.client.commands
    nonzero_indices = [
        index
        for index, command in enumerate(commands)
        if any(abs(value) > 1.0e-9 for value in command[:3])
    ]
    assert scenario.source.odom_lapsed is True
    assert len(nonzero_indices) >= 2
    first_nonzero = nonzero_indices[0]
    resumed_nonzero = next(index for index in nonzero_indices if index > first_nonzero + 1)
    assert commands[first_nonzero + 1][:3] == (0.0, 0.0, 0.0)
    assert all(
        command[:3] == (0.0, 0.0, 0.0)
        for command in commands[first_nonzero + 1 : resumed_nonzero]
    )
    assert scenario.trace["odom_reacquire_holds"]
    assert scenario.trace["odom_reacquisitions"][-1]["zero_switch_cycle"] is True
    assert sum(
        decision.get("material_switch") is True
        for decision in scenario.trace["raw_path_decisions"]
    ) >= 2
