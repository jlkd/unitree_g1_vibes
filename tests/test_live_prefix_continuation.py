"""Moving-prefix integration regressions; no ROS graph or robot commands."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_g1_continuous_path_follower import load_module


def _raw(module, endpoint, *, terminal=False, digest="candidate"):
    return module.RawCloudDetourResult(
        status="CLEAR_DIRECT", reason="controlled raw geometry fixture",
        selected_side=None, waypoints_base_xy=((0.0, 0.0), endpoint),
        path_base_xy=((0.0, 0.0), endpoint), clusters=(),
        evidence={"classification": "CLEAR_DIRECT", "terminal_local_path": terminal,
                  "selected_candidate_name": "DIRECT"}, evidence_digest=digest,
    )

def _snapshot(module, now, seq, *, blocker=False):
    far = np.array([[5.0, 5.0, -0.70]])
    lidar = np.array([[0.40, 0.0, -0.70]]) if blocker else far
    return module.QualifiedCollisionSnapshot(
        acquired_at_s=now, odom_stamp_ns=seq,
        points_by_source={"mid360": lidar, "rgbd": far},
        source_metadata={name: {"stamp_ns": seq} for name in ("mid360", "rgbd")},
        identity=f"snapshot-{seq}",
    )


def _count_geometry_checks(module, monkeypatch):
    calls = []
    original = module.revalidate_raw_cloud_path

    def counted(points, path, **kwargs):
        calls.append((points, tuple(path), kwargs))
        return original(points, path, **kwargs)

    monkeypatch.setattr(module, "revalidate_raw_cloud_path", counted)
    return calls


def test_async_acceptance_certificate_is_reused_for_identical_75_percent_successor(monkeypatch):
    module = load_module()
    calls = _count_geometry_checks(module, monkeypatch)
    helper = module.LiveRawPrefixContinuation()
    raw = _raw(module, (1.5, 0.0), terminal=True)
    pose = (1.5, 0.0, 0.0)
    snapshot = module._freeze_collision_snapshot_for_planning(_snapshot(module, 10.0, 1))
    result = SimpleNamespace(
        request=SimpleNamespace(snapshot=snapshot, pose_map=pose),
        raw_result=raw, recovery_decision=None,
    )
    clear, reason, acceptance = module._revalidate_async_raw_plan_geometry(
        result, now_s=10.0, current_pose_map=pose, current_snapshot=snapshot,
        current_previous_command=(0.2, 0.0, 0.0), current_previous_mode="track",
        goal_pose=(3.0, 0.0, 0.0), require_exact_stamps=True,
        geometry_cache=helper.geometry_cache,
    )
    assert clear and reason is None
    assert acceptance["certificate_reused"] is False
    active = module.ActiveRawPath(
        ((0.0, 0.0), (2.0, 0.0)), False, "CLEAR_DIRECT", None,
        "DIRECT", None, "initial", "initial",
    )
    _, continuation = helper.observe(
        active=active, candidate_result=raw, candidate_pose=pose,
        current_pose=pose, goal_pose=(3.0, 0.0, 0.0),
        previous_command=(0.2, 0.0, 0.0), previous_mode="track",
        current_snapshot=snapshot, now_s=10.0,
    )
    assert len(calls) == 1
    assert continuation["geometry"]["certificate_reused"] is True
    assert continuation["geometry"]["duration_s"] >= 0.0
    assert continuation["qualified_observations"] == 1
    assert acceptance["certified_map_path"] == continuation["geometry"]["certified_map_path"]


@pytest.mark.parametrize("changed", [
    "snapshot_object", "snapshot_identity", "odom_stamp", "source_stamp",
    "path", "pose", "velocity", "mode", "candidate_name", "candidate_side",
    "footprint", "stop_model", "self_filter", "config", "mutable_points",
])
def test_certificate_reuse_requires_every_geometry_input_to_match(monkeypatch, changed):
    module = load_module()
    calls = _count_geometry_checks(module, monkeypatch)
    cache = module.RawPathGeometryCertificateCache()
    snapshot = module._freeze_collision_snapshot_for_planning(_snapshot(module, 10.0, 1))
    kwargs = dict(snapshot=snapshot, path_map=((0.0, 0.0), (1.2, 0.0)),
                  current_pose=(0.0, 0.0, 0.0), previous_command=(0.2, 0.0, 0.0),
                  previous_mode="track", candidate_name="DIRECT", candidate_side=None)
    assert cache.revalidate(**kwargs)[1] is False
    assert cache.revalidate(**kwargs)[1] is True
    assert len(calls) == 1
    if changed == "snapshot_object":
        kwargs["snapshot"] = replace(snapshot)
    elif changed == "snapshot_identity":
        kwargs["snapshot"] = replace(snapshot, identity="changed")
    elif changed == "odom_stamp":
        kwargs["snapshot"] = replace(snapshot, odom_stamp_ns=2)
    elif changed == "source_stamp":
        kwargs["snapshot"] = replace(snapshot, source_metadata={
            "mid360": {"stamp_ns": 2}, "rgbd": {"stamp_ns": 1},
        })
    elif changed == "path":
        kwargs["path_map"] = ((0.0, 0.0), (1.21, 0.0))
    elif changed == "pose":
        kwargs["current_pose"] = (0.01, 0.0, 0.0)
    elif changed == "velocity":
        kwargs["previous_command"] = (0.19, 0.0, 0.0)
    elif changed == "mode":
        kwargs["previous_mode"] = "rotate"
    elif changed == "candidate_name":
        kwargs["candidate_name"] = "OTHER"
    elif changed == "candidate_side":
        kwargs["candidate_side"] = "LEFT"
    elif changed == "footprint":
        monkeypatch.setattr(module, "G1_COLLISION_FOOTPRINT", replace(
            module.G1_COLLISION_FOOTPRINT, physical_body_width_m=0.46,
        ))
    elif changed == "stop_model":
        monkeypatch.setattr(module, "G1_COLLISION_STOP_MODEL", replace(
            module.G1_COLLISION_STOP_MODEL, lateral_uncertainty_m=0.011,
        ))
    elif changed == "self_filter":
        monkeypatch.setattr(module, "G1_SELF_RETURN_EXCLUSION", module.SelfReturnExclusion())
    elif changed == "config":
        monkeypatch.setattr(module, "G1_RAW_CLOUD_DETOUR_CONFIG", replace(
            module.G1_RAW_CLOUD_DETOUR_CONFIG, required_clearance_m=0.101,
        ))
    elif changed == "mutable_points":
        snapshot.points_by_source["mid360"].setflags(write=True)
        snapshot.points_by_source["mid360"][0] = (0.40, 0.0, -0.70)
    refreshed, reused, _ = cache.revalidate(**kwargs)
    assert not reused
    assert len(calls) == 2
    if changed == "mutable_points":
        assert not refreshed.clear


def test_new_snapshot_obstruction_cannot_reuse_prior_clear_successor_certificate(monkeypatch):
    module = load_module()
    calls = _count_geometry_checks(module, monkeypatch)
    helper = module.LiveRawPrefixContinuation()
    active = module.ActiveRawPath(
        ((0.0, 0.0), (2.0, 0.0)), False, "CLEAR_DIRECT", None,
        "DIRECT", None, "initial", "initial",
    )
    common = dict(active=active, candidate_result=_raw(module, (1.5, 0.0), terminal=True),
                  candidate_pose=(1.5, 0.0, 0.0), current_pose=(1.5, 0.0, 0.0),
                  goal_pose=(3.0, 0.0, 0.0), previous_command=(0.2, 0.0, 0.0), previous_mode="track")
    _, first = helper.observe(
        **common, current_snapshot=module._freeze_collision_snapshot_for_planning(_snapshot(module, 10.0, 1)), now_s=10.0,
    )
    assert first["geometry"]["clear"]
    result, second = helper.observe(
        **common, current_snapshot=module._freeze_collision_snapshot_for_planning(_snapshot(module, 10.3, 2, blocker=True)), now_s=10.3,
    )
    assert result is None
    assert len(calls) == 2
    assert second["geometry"]["certificate_reused"] is False
    assert second["geometry"]["clear"] is False
    assert helper.pending_candidate is None


def test_reached_endpoint_is_not_cached_as_a_full_path_certificate(monkeypatch):
    module = load_module()
    calls = _count_geometry_checks(module, monkeypatch)
    cache = module.RawPathGeometryCertificateCache()
    raw = _raw(module, (1.2, 0.0), terminal=True)
    snapshot = module._freeze_collision_snapshot_for_planning(_snapshot(module, 10.0, 1))
    result = SimpleNamespace(
        request=SimpleNamespace(snapshot=snapshot, pose_map=(0.0, 0.0, 0.0)),
        raw_result=raw, recovery_decision=None,
    )
    clear, reason, evidence = module._revalidate_async_raw_plan_geometry(
        result, now_s=10.0, current_pose_map=(1.2, 0.0, 0.0),
        current_snapshot=snapshot, current_previous_command=(0.2, 0.0, 0.0),
        current_previous_mode="track", goal_pose=(1.2, 0.0, 0.0),
        require_exact_stamps=True, geometry_cache=cache,
    )
    assert clear and reason is None
    assert "already reached" in evidence["reason"]
    assert not calls
    _, reused, _ = cache.revalidate(
        snapshot=snapshot, path_map=((0.0, 0.0), (1.2, 0.0)),
        current_pose=(1.2, 0.0, 0.0), previous_command=(0.2, 0.0, 0.0),
        previous_mode="track", candidate_name="DIRECT", candidate_side=None,
    )
    assert not reused
    assert len(calls) == 1

def test_live_successor_freezes_geometry_and_checks_new_lidar_obstruction():
    module = load_module()
    active = module.ActiveRawPath(
        points_map=((0.0, 0.0), (2.0, 0.0)), endpoint_is_terminal=False,
        status="CLEAR_DIRECT", selected_side=None, selected_candidate_name="DIRECT",
        selected_middle_gap=None, evidence_digest="initial", snapshot_identity="initial",
    )
    helper = module.LiveRawPrefixContinuation()
    common = dict(active=active, goal_pose=(3.0, 0.0, 0.0),
                  previous_command=(0.2, 0.0, 0.0), previous_mode="track")
    result, evidence = helper.observe(
        **common, candidate_result=_raw(module, (1.5, 0.0), terminal=True),
        candidate_pose=(1.5, 0.0, 0.0), current_pose=(1.5, 0.0, 0.0),
        current_snapshot=_snapshot(module, 10.0, 1), now_s=10.0,
    )
    assert result is None
    assert evidence["qualified_observations"] == 1
    result, evidence = helper.observe(
        **common, candidate_result=_raw(module, (1.4, 0.0), terminal=True),
        candidate_pose=(1.6, 0.0, 0.0), current_pose=(1.6, 0.0, 0.0),
        current_snapshot=_snapshot(module, 10.3, 2, blocker=True), now_s=10.3,
    )
    assert result is None
    assert evidence["geometry"]["clear"] is False
    assert evidence["ready"] is False
    assert helper.pending_candidate is None
    assert active.points_map == ((0.0, 0.0), (2.0, 0.0))


def test_live_successor_requires_both_generations_and_preserves_frozen_evidence():
    module = load_module()
    helper = module.LiveRawPrefixContinuation()
    active = module.ActiveRawPath(
        ((0.0, 0.0), (2.0, 0.0)), False, "CLEAR_DIRECT", None,
        "DIRECT", None, "initial", "initial",
    )
    common = dict(active=active, goal_pose=(3.0, 0.0, 0.0),
                  previous_command=(0.2, 0.0, 0.0), previous_mode="track")
    first_raw = _raw(module, (1.5, 0.0), terminal=True, digest="first")
    helper.observe(
        **common, candidate_result=first_raw, candidate_pose=(1.5, 0.0, 0.0),
        current_pose=(1.5, 0.0, 0.0), current_snapshot=_snapshot(module, 10.0, 1), now_s=10.0,
    )
    same_sources = replace(_snapshot(module, 10.3, 1), identity="new-odom-only")
    result, _ = helper.observe(
        **common, candidate_result=_raw(module, (1.4, 0.0), terminal=True),
        candidate_pose=(1.6, 0.0, 0.0), current_pose=(1.6, 0.0, 0.0),
        current_snapshot=same_sources, now_s=10.3,
    )
    assert result is None
    result, evidence = helper.observe(
        **common, candidate_result=_raw(module, (1.4, 0.0), terminal=True, digest="second"),
        candidate_pose=(1.6, 0.0, 0.0), current_pose=(1.6, 0.0, 0.0),
        current_snapshot=_snapshot(module, 10.4, 2), now_s=10.4,
    )
    assert result is not None
    assert result.points_map == ((1.5, 0.0), (3.0, 0.0))
    assert evidence["frozen_candidate_digest"] == "first"
    assert evidence["geometry"]["actual_previous_command"] == [0.2, 0.0, 0.0]
    assert evidence["geometry"]["clear"] is True
    assert result.snapshot_identity == "snapshot-2"


def test_same_snapshot_changed_candidate_key_installs_only_new_certified_path():
    module = load_module()
    helper = module.LiveRawPrefixContinuation()
    active = module.ActiveRawPath(
        ((0.0, 0.0), (2.0, 0.0)), False, "CLEAR_DIRECT", None,
        "DIRECT", None, "initial", "initial",
    )
    common = dict(active=active, goal_pose=(3.0, 0.0, 0.0),
                  previous_command=(0.2, 0.0, 0.0), previous_mode="track",
                  candidate_pose=(1.5, 0.0, 0.0), current_pose=(1.5, 0.0, 0.0))
    direct = _raw(module, (1.5, 0.0), terminal=True, digest="direct")
    helper.observe(**common, candidate_result=direct,
                   current_snapshot=_snapshot(module, 10.0, 1), now_s=10.0)
    detour = replace(
        direct, status="DETOUR", selected_side="LEFT", evidence_digest="detour",
        path_base_xy=((0.0, 0.0), (0.5, 0.1), (1.5, 0.0)),
        evidence={**direct.evidence, "selected_candidate_name": "LEFT"},
    )
    helper.observe(**common, candidate_result=detour,
                   current_snapshot=_snapshot(module, 10.0, 1), now_s=10.0)
    result, evidence = helper.observe(
        **common, candidate_result=detour,
        current_snapshot=_snapshot(module, 10.3, 2), now_s=10.3,
    )
    assert result is not None
    assert result.points_map == ((1.5, 0.0), (2.0, 0.1), (3.0, 0.0))
    assert result.status == "DETOUR"
    assert result.selected_side == "LEFT"
    assert evidence["frozen_candidate_digest"] == "detour"
    assert evidence["geometry"]["certified_map_path"] == [list(p) for p in result.points_map]


def test_off_path_successor_certificate_preserves_installed_tracker_vertices():
    module = load_module()
    helper = module.LiveRawPrefixContinuation()
    active = module.ActiveRawPath(
        ((0.0, 0.0), (1.0, 0.0)), False, "CLEAR_DIRECT", None,
        "DIRECT", None, "initial", "initial",
    )
    candidate = _raw(module, (1.2, 0.0), terminal=True)
    common = dict(active=active, candidate_result=candidate,
                  candidate_pose=(0.8, 0.05, 0.0), current_pose=(0.8, 0.0, 0.0),
                  goal_pose=(2.0, 0.05, 0.0), previous_command=(0.2, 0.0, 0.15),
                  previous_mode="track")
    helper.observe(**common, current_snapshot=_snapshot(module, 10.0, 1), now_s=10.0)
    result, evidence = helper.observe(
        **common, current_snapshot=_snapshot(module, 10.3, 2), now_s=10.3,
    )
    assert result is not None
    assert result.points_map == ((0.8, 0.05), (2.0, 0.05))
    assert evidence["geometry"]["certified_map_path"] == [list(p) for p in result.points_map]
    assert evidence["geometry"]["clear"]


def test_bad_successor_stamps_decline_candidate_without_changing_active_prefix():
    module = load_module()
    helper = module.LiveRawPrefixContinuation()
    active = module.ActiveRawPath(
        ((0.0, 0.0), (1.0, 0.0)), False, "CLEAR_DIRECT", None,
        "DIRECT", None, "initial", "initial",
    )
    result, evidence = helper.observe(
        active=active, candidate_result=_raw(module, (1.2, 0.0), terminal=True),
        candidate_pose=(0.8, 0.0, 0.0), current_pose=(0.8, 0.0, 0.0),
        goal_pose=(2.0, 0.0, 0.0), previous_command=(0.2, 0.0, 0.0), previous_mode="track",
        current_snapshot=replace(_snapshot(module, 10.0, 1), source_metadata={}), now_s=10.0,
    )
    assert result is None
    assert evidence["reason"] == "successor_source_identity_unavailable"
    assert active.points_map == ((0.0, 0.0), (1.0, 0.0))


def test_command_loop_hands_off_at_75_percent_without_endpoint_stop(monkeypatch):
    module = load_module()

    class Clock:
        now = 0.0
        x = 0.0
        vx = 0.0

        def __call__(self):
            return self.now

        def advance(self, dt):
            dt = max(0.0, dt)
            self.x += self.vx * dt
            self.now += dt

    clock = Clock()

    class Client:
        def SetVelocity(self, vx, vy, omega, watchdog):
            clock.vx = vx
            return 0

    class Planner:
        def plan(self, _points, goal, **_kwargs):
            length = min(1.2, float(goal[0]))
            return _raw(module, (length, 0.0), terminal=length >= goal[0] - 1e-9)

    class Source:
        path_points = module.direct_route_points((0.0, 0.0, 0.0), (2.6, 0.0, 0.0))
        path_planned_from = (0.0, 0.0, 0.0)
        path_version = 1
        path_received_at = 0.0
        plan_pending = False

        def __init__(self):
            self.last_collision_guard = {"state": "CLEAR", "sources": {}}
            self.published_paths = []

        def poll(self, timeout):
            clock.advance(timeout)

        def current_map_pose(self, _now):
            return (clock.x, 0.0, 0.0), {}

        def acquire_collision_snapshot(self, now):
            return _snapshot(module, now, int(now * 1e9) + 1)

        def evaluate_collision_snapshot(self, snapshot, vx, omega, previous_vx,
                                        previous_omega, *, vy_mps=0.0, previous_vy_mps=0.0):
            decision = module.evaluate_swept_footprint(
                snapshot.points_by_source, vx_mps=vx, vy_mps=vy_mps,
                omega_rad_s=omega, previous_vx_mps=previous_vx,
                previous_vy_mps=previous_vy_mps, previous_omega_rad_s=previous_omega,
                footprint=module.G1_COLLISION_FOOTPRINT,
                stop_model=module.G1_COLLISION_STOP_MODEL,
                required_clearance_m=module.G1_RAW_CLOUD_DETOUR_CONFIG.required_clearance_m,
            )
            assert decision.state == "CLEAR"
            self.last_collision_guard = {"state": decision.state, "sources": {}}
            return self.last_collision_guard

        def publish_runtime_path(self, points):
            self.published_paths.append(points)

    recovery_type = module.ActiveLocalRecoveryPlanner
    monkeypatch.setattr(module, "StableRawCloudDetourPlanner", lambda *_a, **_k: Planner())
    monkeypatch.setattr(module, "ActiveLocalRecoveryPlanner", lambda config: recovery_type(
        replace(config, startup_observation_sweep_rad=0.0)
    ))
    monkeypatch.setattr(module.base, "require_running_fsm", lambda _: (501, 0))
    monkeypatch.setattr(module.base.walk_safety, "_rpc_code", lambda *_: None)
    monkeypatch.setattr(module.base.planar, "send_zero_burst", lambda *_a, **_k: None)
    trace = {"samples": [], "fsm_samples": []}
    result = module.execute_raw_guarded_reviewed_path(
        Client(), Source(), (0.0, 0.0, 0.0), (2.6, 0.0, 0.0), 25.0,
        trace, direct_route=True, monotonic=clock, sleep=clock.advance,
    )
    assert result["status"] == "success"
    handoffs = [event for event in trace["raw_prefix_continuations"] if event["ready"]]
    assert len(handoffs) >= 1
    assert all(event["progress_fraction"] >= 0.75 for event in handoffs)
    assert all(event["geometry"]["clear"] for event in handoffs)
    revocations = [event for event in trace["raw_prefix_commitments"] if event["event"] == "revoked"]
    assert all("successor" in event["reason"] for event in revocations)
    for handoff in handoffs:
        nearby = [sample for sample in trace["samples"]
                  if abs(sample["elapsed_s"] - handoff["elapsed_s"]) <= 0.11]
        assert nearby
        assert all(sample.get("command", {}).get("vx", 0.0) > 0.0 for sample in nearby)
    assert not trace.get("recovery_execution_context_resets")
