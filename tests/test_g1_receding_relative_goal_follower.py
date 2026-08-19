import contextlib
import io
import math
from pathlib import Path
from unittest import mock

import pytest

import g1_receding_relative_goal_follower as follower


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, float(seconds))


class FakeClient:
    def __init__(self, *, mode=0, clock=None):
        self.mode = mode
        self.clock = clock
        self.calls = []
        self.timed_calls = []
        self.current = (0.0, 0.0, 0.0)

    def GetFsmId(self):
        return 0, 501

    def GetFsmMode(self):
        return 0, self.mode

    def SetVelocity(self, vx, vy, omega, duration):
        self.current = (float(vx), float(vy), float(omega))
        self.calls.append((float(vx), float(vy), float(omega), float(duration)))
        if self.clock is not None:
            self.timed_calls.append((self.clock.monotonic(), *self.calls[-1]))
        return 0


class DynamicSource:
    """Deterministic body-velocity plant with forward-induced lateral slip."""

    def __init__(
        self,
        clock,
        client,
        *,
        gain=1.0,
        forward_slip_ratio=0.0,
        publisher_count=1,
    ):
        self.clock = clock
        self.client = client
        self.gain = float(gain)
        self.forward_slip_ratio = float(forward_slip_ratio)
        self.publishers = int(publisher_count)
        self.latest = None
        self.fatal_error = None
        self.sequence = 0
        self.stamp_ns = 0
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.last_time = clock.monotonic()

    def poll(self, timeout):
        if timeout > 0.0:
            self.clock.sleep(timeout)
        now = self.clock.monotonic()
        elapsed = now - self.last_time
        self.last_time = now
        vx, vy, omega = self.client.current
        cosine = math.cos(self.yaw)
        sine = math.sin(self.yaw)
        self.x += (cosine * vx - sine * vy) * elapsed * self.gain
        self.y += (sine * vx + cosine * vy) * elapsed * self.gain
        if vx != 0.0:
            self.y += abs(vx) * elapsed * self.forward_slip_ratio
        self.yaw = follower.base.wrap_angle(self.yaw + omega * elapsed)
        self.sequence += 1
        self.stamp_ns += 100_000_000
        self.latest = follower.Pose2D(
            x=self.x,
            y=self.y,
            yaw=self.yaw,
            stamp_ns=self.stamp_ns,
            received_at=now,
            sequence=self.sequence,
        )

    def publisher_count(self):
        return self.publishers


class TwoStageCoastingSource(DynamicSource):
    """Adds gait staging, post-zero coast, and damped lateral body sway."""

    def __init__(self, clock, client):
        super().__init__(clock, client)
        self.command_elapsed = 0.0
        self.was_nonzero = False
        self.last_world_velocity = (0.0, 0.0)
        self.coast_remaining = 0.0
        self.sway_elapsed = 0.0
        self.sway_remaining = 0.0
        self.previous_sway_y = 0.0
        self.previous_sway_yaw = 0.0

    def poll(self, timeout):
        if timeout > 0.0:
            self.clock.sleep(timeout)
        now = self.clock.monotonic()
        elapsed = now - self.last_time
        self.last_time = now
        vx, vy, omega = self.client.current
        nonzero = bool(vx or vy or omega)

        if nonzero:
            if not self.was_nonzero:
                self.command_elapsed = 0.0
                self.coast_remaining = 0.0
                self.sway_remaining = 0.0
                self.previous_sway_y = 0.0
                self.previous_sway_yaw = 0.0
            self.command_elapsed += elapsed
            if self.command_elapsed < 0.20:
                stage_gain = 0.55
            elif self.command_elapsed < 0.40:
                stage_gain = 0.0
            else:
                stage_gain = 1.15
            world_vx = vx * stage_gain
            world_vy = vy * stage_gain
            self.x += world_vx * elapsed
            self.y += world_vy * elapsed
            if vx:
                self.y += abs(world_vx) * elapsed * 0.22
            self.last_world_velocity = (world_vx, world_vy)
        else:
            if self.was_nonzero:
                self.coast_remaining = 0.65
                self.sway_remaining = 1.80
                self.sway_elapsed = 0.0
                self.previous_sway_y = 0.0
                self.previous_sway_yaw = 0.0
            if self.coast_remaining > 0.0:
                active = min(elapsed, self.coast_remaining)
                self.coast_remaining -= active
                self.x += self.last_world_velocity[0] * active * 0.30
                self.y += self.last_world_velocity[1] * active * 0.30
            elif self.sway_remaining > 0.0:
                active = min(elapsed, self.sway_remaining)
                self.sway_remaining -= active
                self.sway_elapsed += active
                decay = math.exp(-self.sway_elapsed / 0.55)
                sway_y = 0.035 * decay * math.sin(2.0 * math.pi * self.sway_elapsed / 0.55)
                sway_yaw = math.radians(2.5) * decay * math.sin(
                    2.0 * math.pi * self.sway_elapsed / 0.65
                )
                self.y += sway_y - self.previous_sway_y
                self.yaw = follower.base.wrap_angle(
                    self.yaw + sway_yaw - self.previous_sway_yaw
                )
                self.previous_sway_y = sway_y
                self.previous_sway_yaw = sway_yaw

        self.was_nonzero = nonzero
        self.sequence += 1
        self.stamp_ns += 100_000_000
        self.latest = follower.Pose2D(
            x=self.x,
            y=self.y,
            yaw=self.yaw,
            stamp_ns=self.stamp_ns,
            received_at=now,
            sequence=self.sequence,
        )


def pose(x=0.0, y=0.0, yaw=0.0, *, sequence=1, received=0.0):
    return follower.Pose2D(
        x=float(x),
        y=float(y),
        yaw=float(yaw),
        stamp_ns=sequence * 100_000_000,
        received_at=float(received),
        sequence=int(sequence),
    )


def metrics(x_error, y_error, *, cross_track=0.0):
    return follower.ControlMetrics(
        remaining_m=math.hypot(x_error, y_error),
        body_error_x_m=float(x_error),
        body_error_y_m=float(y_error),
        displacement_m=0.0,
        cross_track_m=float(cross_track),
        yaw_drift_rad=0.0,
    )


def new_trace():
    return {
        "actions": [],
        "samples": [],
        "safety_events": [],
        "cleanup_errors": [],
    }


def test_request_caps_and_integer_corrections():
    assert follower.validate_request(0.25, 0.0, 35.0, 0.75, 6) == (
        0.25,
        0.0,
        35.0,
        0.75,
        6,
    )
    for values in (
        (0.31, 0.0, 35.0, 0.75, 6),
        (0.25, 0.01, 35.0, 0.75, 6),
        (0.25, 0.0, 60.1, 0.75, 6),
        (0.25, 0.0, 35.0, 0.30, 6),
        (0.25, 0.0, 35.0, 0.75, 9),
        (float("nan"), 0.0, 35.0, 0.75, 6),
    ):
        with pytest.raises(ValueError):
            follower.validate_request(*values)
    with pytest.raises(ValueError):
        follower.validate_request(0.25, 0.0, 35.0, 0.75, 2.5)


def test_trace_derived_forward_and_backward_residuals_prioritize_route_recovery():
    forward = metrics(0.1539514, 0.0436244, cross_track=0.0345029)
    axis, reason, command, duration = follower.correction_command(forward, 0.75)
    assert axis == "y"
    assert reason == "route-deviation priority"
    assert command == (0.0, follower.LATERAL_SPEED_MPS, 0.0)
    assert duration == pytest.approx(follower.MIN_LATERAL_PULSE_SECONDS)

    backward = metrics(-0.1216216, 0.1048180, cross_track=0.1002755)
    axis, reason, command, duration = follower.correction_command(backward, 0.75)
    assert axis == "y"
    assert reason == "route-deviation priority"
    assert command == (0.0, follower.LATERAL_SPEED_MPS, 0.0)
    assert duration == pytest.approx(abs(backward.body_error_y_m) / 0.15)


def test_small_route_error_keeps_longitudinal_action_and_never_yaw():
    state = metrics(0.16, 0.02, cross_track=0.02)
    axis, _, command, duration = follower.correction_command(state, 0.75)
    assert axis == "x"
    assert command == (follower.LONGITUDINAL_SPEED_MPS, 0.0, 0.0)
    assert duration == pytest.approx(0.75)
    assert sum(value != 0.0 for value in command) == 1


def test_whole_window_settle_rejects_returning_oscillation():
    history = [
        (0.00, pose(0.00, sequence=1)),
        (0.25, pose(0.00, sequence=2)),
        (0.50, pose(0.031, sequence=3)),
        (0.75, pose(0.00, sequence=4)),
        (1.00, pose(0.00, sequence=5)),
    ]
    stable, settled, details = follower.robust_settled_endpoint(history, 1.0)
    assert not stable
    assert settled is not None
    assert details["max_radius_from_median_m"] == pytest.approx(0.031)


def test_robust_settle_uses_window_center_not_last_jitter_sample():
    history = [
        (0.00, pose(0.100, sequence=1)),
        (0.25, pose(0.101, sequence=2)),
        (0.50, pose(0.099, sequence=3)),
        (0.75, pose(0.100, sequence=4)),
        (1.00, pose(0.118, sequence=5)),
    ]
    stable, settled, _ = follower.robust_settled_endpoint(history, 1.0)
    assert stable
    assert settled.x == pytest.approx(0.100)
    assert settled.x != history[-1][1].x


def test_saved_soft_mat_window_is_not_misclassified_as_settled():
    # Unique samples from manual_forward025_20260730T062142Z, action 1.  The
    # old first/last test accepted this returning sway; the cluster must not.
    samples = [
        (0.00, 0.1151901, -0.0293540, -0.0451184),
        (0.10, 0.1127873, -0.0127553, -0.0461648),
        (0.20, 0.1148655, +0.0135909, -0.0516187),
        (0.30, 0.1162453, +0.0398181, -0.0607143),
        (0.40, 0.1194412, +0.0485661, -0.0635062),
        (0.50, 0.1209314, +0.0497203, -0.0705823),
        (0.60, 0.1226483, +0.0395341, -0.0717157),
        (0.70, 0.1226028, +0.0193370, -0.0635429),
        (0.80, 0.1199693, -0.0006455, -0.0561525),
        (1.00, 0.1164288, -0.0175718, -0.0553646),
    ]
    history = [
        (t, pose(x, y, yaw, sequence=index + 1))
        for index, (t, x, y, yaw) in enumerate(samples)
    ]
    stable, _, details = follower.robust_settled_endpoint(history, 1.0)
    assert not stable
    assert details["max_radius_from_median_m"] > 0.04


def test_soft_floor_drift_is_corrected_at_settled_endpoints():
    clock = FakeClock()
    client = FakeClient(clock=clock)
    source = DynamicSource(clock, client, forward_slip_ratio=0.25)
    trace = new_trace()
    with mock.patch.object(
        follower.base, "latch_goal", wraps=follower.base.latch_goal
    ) as latch:
        result = follower.execute_receding_goal(
            client,
            source,
            0.25,
            0.0,
            35.0,
            0.75,
            6,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert latch.call_count == 1
    assert result["status"] == "success"
    assert result["final_metrics"].remaining_m <= follower.GOAL_TOLERANCE_M
    assert len(trace["actions"]) >= 3
    assert trace["actions"][0]["active_axis"] == "x"
    assert any(
        action["active_axis"] == "y"
        and action["decision_reason"] == "route-deviation priority"
        for action in trace["actions"][1:]
    )
    assert trace["target_latched_once"] is True
    assert trace["goal_odom"]["x"] == pytest.approx(0.25)
    assert trace["goal_odom"]["y"] == pytest.approx(0.0)
    assert all(sample["command"]["omega"] == 0.0 for sample in trace["samples"])
    assert all(
        not (sample["command"]["vx"] and sample["command"]["vy"])
        for sample in trace["samples"]
    )
    decisions = [sample for sample in trace["samples"] if sample["decision_eligible"]]
    assert decisions
    assert all(sample["phase"].endswith("_evaluation") for sample in decisions)
    nonzero_groups = []
    current_group = []
    for call in client.timed_calls:
        if call[1:4] != (0.0, 0.0, 0.0):
            current_group.append(call)
        elif current_group:
            nonzero_groups.append(current_group)
            current_group = []
    if current_group:
        nonzero_groups.append(current_group)
    assert len(nonzero_groups) == len(trace["actions"])
    for previous, following in zip(nonzero_groups, nonzero_groups[1:]):
        assert following[0][0] - previous[-1][0] >= follower.SETTLE_MIN_SECONDS
    assert client.calls[-follower.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, follower.WATCHDOG_SECONDS)
    ] * follower.planar.STOP_REPETITIONS


def test_two_stage_gait_and_delayed_coast_settle_before_replanning():
    clock = FakeClock()
    client = FakeClient(clock=clock)
    source = TwoStageCoastingSource(clock, client)
    trace = new_trace()
    result = follower.execute_receding_goal(
        client,
        source,
        0.25,
        0.0,
        45.0,
        0.75,
        6,
        trace,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert result["status"] == "success"
    assert result["final_metrics"].remaining_m <= follower.GOAL_TOLERANCE_M
    assert trace["actions"]
    assert all(
        action["stability"]["window_s"] >= follower.SETTLE_WINDOW_SECONDS * 0.90
        for action in trace["actions"]
    )
    # No new non-zero pulse may begin until the complete minimum settling
    # interval has elapsed after the preceding pulse.  The whole-window
    # stability check independently rejects any remaining coast or sway.
    groups = []
    current = []
    for call in client.timed_calls:
        if call[1:4] != (0.0, 0.0, 0.0):
            current.append(call)
        elif current:
            groups.append(current)
            current = []
    for previous, following in zip(groups, groups[1:]):
        assert (
            following[0][0] - previous[-1][0]
            >= follower.SETTLE_MIN_SECONDS
        )


def test_no_progress_aborts_and_final_stop_is_attempted():
    clock = FakeClock()
    client = FakeClient()
    source = DynamicSource(clock, client, gain=0.0)
    trace = new_trace()
    with pytest.raises(follower.SafetyAbort, match="stalled across 3"):
        follower.execute_receding_goal(
            client,
            source,
            0.25,
            0.0,
            35.0,
            0.75,
            6,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert len(trace["actions"]) == 3
    assert client.calls[-follower.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, follower.WATCHDOG_SECONDS)
    ] * follower.planar.STOP_REPETITIONS


def test_correction_limit_preserves_last_settled_endpoint():
    clock = FakeClock()
    client = FakeClient()
    source = DynamicSource(clock, client, gain=0.0)
    trace = new_trace()
    with pytest.raises(follower.SafetyAbort, match="correction limit 1"):
        follower.execute_receding_goal(
            client,
            source,
            0.25,
            0.0,
            20.0,
            0.75,
            1,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert trace["action_count"] == 1
    assert trace["final_pose"] == trace["actions"][-1]["settled_pose"]
    assert trace["final_metrics"] == trace["actions"][-1]["settled_metrics"]


def test_hard_route_guard_records_offending_pose_and_metrics():
    start = pose()
    goal = follower.base.latch_goal(start, 0.25, 0.0)
    trace = new_trace()
    offending = pose(0.10, follower.MAX_ROUTE_DEVIATION_M + 0.001)
    with pytest.raises(follower.SafetyAbort, match="hard route-deviation"):
        follower._guard_geometry(
            goal,
            offending,
            trace,
            phase="test",
            action_index=2,
        )
    assert trace["safety_events"][-1]["pose"]["y"] == pytest.approx(offending.y)
    assert trace["safety_events"][-1]["metrics"]["cross_track_m"] > 0.15


def test_settled_regression_cannot_be_hidden_by_route_improvement():
    trace = new_trace()
    regressed = metrics(0.20, 0.0, cross_track=0.01)
    location = pose(0.05, 0.01)
    with pytest.raises(follower.SafetyAbort, match="best was 0.100"):
        follower._guard_settled_regression(
            0.10,
            location,
            regressed,
            trace,
            action_index=3,
        )
    assert trace["safety_events"][-1]["metrics"]["remaining_m"] == pytest.approx(
        0.20
    )


def test_multiple_odom_publishers_abort_before_motion():
    clock = FakeClock()
    client = FakeClient()
    source = DynamicSource(clock, client, publisher_count=2)
    trace = new_trace()
    with pytest.raises(follower.SafetyAbort, match="no fresh, single-publisher"):
        follower.execute_receding_goal(
            client,
            source,
            0.25,
            0.0,
            35.0,
            0.75,
            6,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert not any(call[:3] != (0.0, 0.0, 0.0) for call in client.calls)


def test_dry_run_opens_no_ros_sdk_lock_or_trace(tmp_path):
    output = tmp_path / "must_not_exist.json"
    stdout = io.StringIO()
    with mock.patch.object(
        follower.base, "RosOdomSource", side_effect=AssertionError("ROS opened")
    ), mock.patch.object(
        follower.planar, "load_sdk", side_effect=AssertionError("SDK loaded")
    ), mock.patch.object(
        follower.base, "CommandOwnerLock", side_effect=AssertionError("lock opened")
    ), contextlib.redirect_stdout(stdout):
        result = follower.main(["--output", str(output)])
    assert result == 0
    assert not output.exists()
    assert "No ROS/SDK import" in stdout.getvalue()


def test_execute_attestations_fail_before_dependencies_or_trace(tmp_path):
    output = tmp_path / "refused.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = follower.main(["--execute", "--output", str(output)])
    assert result == 2
    assert not output.exists()
    assert "missing execute attestations" in stdout.getvalue()


def test_source_has_no_mode_write_low_level_or_yaw_command_path():
    source = Path(follower.__file__).read_text(encoding="utf-8")
    assert "Set" + "FsmId" not in source
    assert "Set" + "FsmMode" not in source
    assert "rt/" + "lowcmd" not in source
    assert "rt/" + "arm_sdk" not in source
    assert "omega_commanded\": False" in source
