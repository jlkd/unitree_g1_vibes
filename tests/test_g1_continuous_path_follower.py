import importlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pytest


MODULE = "g1_continuous_path_follower"


def load_module():
    sys.modules.pop(MODULE, None)
    return importlib.import_module(MODULE)


def test_import_is_ros_and_sdk_side_effect_free():
    before = set(sys.modules)
    load_module()
    added = set(sys.modules) - before
    assert "rclpy" not in added
    assert not any(name.startswith("unitree_sdk2py") for name in added)


def test_mission_request_accepts_dashboard_envelope():
    module = load_module()
    start, goal, duration = module.validate_mission_request(
        (0.0, 0.0, 0.0), (1.5, -2.5, math.pi / 2), 90.0
    )
    assert start == (0.0, 0.0, 0.0)
    assert goal == (1.5, -2.5, math.pi / 2)
    assert duration == 90.0


def test_mission_request_rejects_outside_envelope():
    module = load_module()
    with pytest.raises(ValueError, match="envelope"):
        module.validate_mission_request((0.0, 0.0, 0.0), (1.51, 0.0, 0.0), 90.0)


def test_path_geometry_checks_every_point_and_endpoints():
    module = load_module()
    assert module._validate_path_geometry(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 2.0, 0.0),
        ((0.0, 0.0), (1.0, 2.0)),
    ) is None
    assert "envelope" in module._validate_path_geometry(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        ((0.0, 0.0), (1.6, 0.0)),
    )
    assert "endpoint" in module._validate_path_geometry(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        ((0.0, 0.0), (0.8, 0.0)),
    )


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


def test_physical_execution_is_locked_before_ros_sdk_or_trace(tmp_path):
    module = load_module()
    output = tmp_path / "execute-trace.json"
    plan = tmp_path / "reviewed.plan.json"
    plan.write_text(
        json.dumps(_reviewed_v2_document(module)), encoding="utf-8"
    )
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "0.5",
            "--goal-y", "0.1", "--goal-yaw", "0.2", "--output", str(output),
            "--initial-plan", str(plan),
            "--execute", "--feet-loaded", "--harness", "--clear-area",
            "--operator-ready", "--require-fused-obstacle-guard",
            "--confirmation", module.CONFIRMATION,
        ]
    )
    assert result == 2
    assert module.ROLLING_HORIZON_EXECUTION_RELEASED is False
    assert not output.exists()


def test_execute_requires_reviewed_terminal_plan_even_if_release_latch_changes(
    tmp_path, monkeypatch
):
    module = load_module()
    output = tmp_path / "must-not-exist.json"
    monkeypatch.setattr(module, "ROLLING_HORIZON_EXECUTION_RELEASED", True)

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


def test_feedback_qos_uses_latest_sample_and_held_tf_is_not_expired():
    module = load_module()
    source = open(module.__file__, encoding="utf-8").read()
    assert "depth=1" in source
    assert "TF_STALE_SECONDS" not in source
    assert module.READY_STALE_SECONDS == 0.75


def test_odometry_receipt_and_header_latency_have_separate_bounds():
    module = load_module()
    assert module.ODOM_RECEIVE_STALE_SECONDS == pytest.approx(0.30)
    assert module.ODOM_HEADER_STALE_SECONDS == pytest.approx(0.50)
    assert module.ODOM_HEADER_STALE_SECONDS > module.ODOM_RECEIVE_STALE_SECONDS


def _reviewed_v2_document(module, *, terminal=True):
    from g1_nav_dashboard.reviewed_plan_v2 import (
        ReviewedCostmapEvidence,
        ReviewedPlanEvidence,
        reviewed_plan_document,
    )

    final_target = [0.5, 0.1, 0.2] if terminal else [0.8, 0.1, 0.2]
    route_endpoint = [0.5, 0.1, 0.2]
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


def test_nonterminal_reviewed_plan_is_distinct_and_never_executes(tmp_path):
    module = load_module()
    plan = tmp_path / "staging.plan.json"
    document = _reviewed_v2_document(module, terminal=False)
    plan.write_text(json.dumps(document), encoding="utf-8")

    reviewed = module.load_reviewed_plan(
        str(plan), (0.0, 0.0, 0.0), (0.8, 0.1, 0.2)
    )
    assert reviewed.staging is True
    assert reviewed.terminal is False
    assert reviewed.route_endpoint == (0.5, 0.1, 0.2)
    assert reviewed.final_target == (0.8, 0.1, 0.2)

    output = tmp_path / "must-not-exist.json"
    result = module.main(
        [
            "--mission-start-x", "0", "--mission-start-y", "0",
            "--mission-start-yaw", "0", "--goal-x", "0.8", "--goal-y", "0.1",
            "--goal-yaw", "0.2", "--initial-plan", str(plan), "--output", str(output),
            "--execute", "--feet-loaded", "--harness", "--clear-area",
            "--operator-ready", "--require-fused-obstacle-guard",
            "--confirmation", module.CONFIRMATION,
        ]
    )
    assert result == 2
    assert not output.exists()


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
        "def execute_continuous_path", 1
    )[1].split("def build_parser", 1)[0]
    evaluate_at = execute_source.index("progress_watchdog.evaluate(")
    rpc_at = execute_source.index("client.SetVelocity(")
    mark_at = execute_source.index("progress_watchdog.mark_sent(")
    assert evaluate_at < rpc_at < mark_at


def test_fused_collision_guard_is_exact_time_and_runs_before_every_rpc():
    module = load_module()
    source = open(module.__file__, encoding="utf-8").read()
    execute_source = source.split(
        "def execute_continuous_path", 1
    )[1].split("def build_parser", 1)[0]
    guard_at = execute_source.index("source.collision_guard(")
    rpc_at = execute_source.index("client.SetVelocity(")
    assert guard_at < rpc_at
    assert "lookup_transform_full(" in source
    assert "Time.from_msg(message.header.stamp)" in source
    assert "Time()" not in source.split("def collision_guard", 1)[1].split(
        "def _ready_callback", 1
    )[0]
    assert "ReliabilityPolicy.BEST_EFFORT" in source
    assert "--require-fused-obstacle-guard" in source
