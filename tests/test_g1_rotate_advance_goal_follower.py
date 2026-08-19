import contextlib
import io
import math
from pathlib import Path
from unittest import mock

import pytest

import g1_rotate_advance_goal_follower as follower


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, float(seconds))


class FakeClient:
    def __init__(self, *, mode=0):
        self.mode = mode
        self.current = (0.0, 0.0, 0.0)
        self.calls = []

    def GetFsmId(self):
        return 0, 501

    def GetFsmMode(self):
        return 0, self.mode

    def SetVelocity(self, vx, vy, omega, duration):
        self.current = (float(vx), float(vy), float(omega))
        self.calls.append((*self.current, float(duration)))
        return 0


class DifferentialSource:
    """A deterministic body-frame unicycle with no post-stop motion."""

    def __init__(self, clock, client, *, linear_gain=1.0, angular_gain=1.0):
        self.clock = clock
        self.client = client
        self.linear_gain = float(linear_gain)
        self.angular_gain = float(angular_gain)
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
        assert vy == 0.0
        cosine = math.cos(self.yaw)
        sine = math.sin(self.yaw)
        self.x += cosine * vx * elapsed * self.linear_gain
        self.y += sine * vx * elapsed * self.linear_gain
        self.yaw = follower.base.wrap_angle(
            self.yaw + omega * elapsed * self.angular_gain
        )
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
        return 1


def new_trace():
    return {
        "actions": [],
        "samples": [],
        "safety_events": [],
        "cleanup_errors": [],
    }


def assert_separated_commands(calls):
    for vx, vy, omega, watchdog in calls:
        assert vy == 0.0
        assert watchdog == pytest.approx(follower.WATCHDOG_SECONDS)
        assert not (vx and omega)


def test_request_bounds_and_first_gate_geometry():
    assert follower.validate_request(0.25, 0.10, 75.0, 10) == (
        0.25,
        0.10,
        75.0,
        10,
    )
    for values in (
        (0.10, 0.0, 75.0, 10),
        (0.31, 0.0, 75.0, 10),
        (0.10, 0.11, 75.0, 10),
        (-0.20, 0.0, 75.0, 10),
        (0.25, 0.10, 91.0, 10),
        (0.25, 0.10, 75.0, 13),
        (float("nan"), 0.0, 75.0, 10),
    ):
        with pytest.raises(ValueError):
            follower.validate_request(*values)
    with pytest.raises(ValueError):
        follower.validate_request(0.25, 0.10, 75.0, 2.5)


def test_policy_turns_with_signed_yaw_then_advances_without_lateral_velocity():
    left = follower.HeadingMetrics(0.25, 0.3, 0.3, 0.0, 0.0)
    kind, _, command, duration = follower.select_action(left)
    assert kind == "turn"
    assert command == (0.0, 0.0, follower.TURN_RATE_RAD_S)
    assert follower.MIN_TURN_PULSE_SECONDS <= duration <= follower.MAX_TURN_PULSE_SECONDS

    right = follower.HeadingMetrics(0.25, -0.3, -0.3, 0.0, 0.0)
    kind, _, command, _ = follower.select_action(right)
    assert kind == "turn"
    assert command == (0.0, 0.0, -follower.TURN_RATE_RAD_S)

    aligned = follower.HeadingMetrics(0.25, 0.0, 0.0, 0.0, 0.0)
    kind, _, command, duration = follower.select_action(aligned)
    assert kind == "advance"
    assert command == (follower.FORWARD_SPEED_MPS, 0.0, 0.0)
    assert follower.MIN_FORWARD_PULSE_SECONDS <= duration <= follower.MAX_FORWARD_PULSE_SECONDS


@pytest.mark.parametrize("left", [0.10, -0.10])
def test_closed_loop_reaches_signed_diagonal_goal_and_always_stops(left):
    clock = FakeClock()
    client = FakeClient()
    source = DifferentialSource(clock, client)
    trace = new_trace()
    result = follower.execute_rotate_advance_goal(
        client,
        source,
        0.25,
        left,
        75.0,
        10,
        trace,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert result["status"] == "success"
    assert result["final_metrics"].remaining_m <= follower.GOAL_TOLERANCE_M
    assert any(call[2] > 0.0 for call in client.calls) is (left > 0.0)
    assert any(call[2] < 0.0 for call in client.calls) is (left < 0.0)
    assert any(call[0] > 0.0 for call in client.calls)
    assert_separated_commands(client.calls)
    assert client.calls[-follower.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, follower.WATCHDOG_SECONDS)
    ] * follower.planar.STOP_REPETITIONS
    assert trace["final_metrics"]["remaining_m"] <= follower.GOAL_TOLERANCE_M


def test_stalled_plant_aborts_and_finishes_with_zero_burst():
    clock = FakeClock()
    client = FakeClient()
    source = DifferentialSource(clock, client, linear_gain=0.0, angular_gain=0.0)
    trace = new_trace()
    with pytest.raises(follower.SafetyAbort, match="stalled across 3"):
        follower.execute_rotate_advance_goal(
            client,
            source,
            0.25,
            0.10,
            75.0,
            10,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert_separated_commands(client.calls)
    assert client.calls[-follower.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, follower.WATCHDOG_SECONDS)
    ] * follower.planar.STOP_REPETITIONS
    assert trace["final_metrics"]["remaining_m"] == pytest.approx(
        math.hypot(0.25, 0.10)
    )


def test_action_limit_keeps_last_robust_endpoint():
    clock = FakeClock()
    client = FakeClient()
    source = DifferentialSource(clock, client)
    trace = new_trace()
    with pytest.raises(follower.SafetyAbort, match="action limit 1"):
        follower.execute_rotate_advance_goal(
            client,
            source,
            0.25,
            0.10,
            75.0,
            1,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert trace["action_count"] == 1
    assert trace["final_pose"]["yaw_deg"] > 0.0
    assert trace["final_metrics"]["remaining_m"] > follower.GOAL_TOLERANCE_M


def test_dry_run_has_no_runtime_side_effects(tmp_path):
    output = tmp_path / "must_not_exist.json"
    stdout = io.StringIO()
    with mock.patch.object(
        follower.base,
        "RosOdomSource",
        side_effect=AssertionError("ROS opened"),
    ), mock.patch.object(
        follower.planar,
        "load_sdk",
        side_effect=AssertionError("SDK loaded"),
    ), mock.patch.object(
        follower.base,
        "CommandOwnerLock",
        side_effect=AssertionError("lock opened"),
    ), contextlib.redirect_stdout(stdout):
        result = follower.main(["--output", str(output)])
    assert result == 0
    assert not output.exists()
    assert "[DRY RUN]" in stdout.getvalue()


def test_execute_requires_attestations_and_exact_confirmation(tmp_path):
    output = tmp_path / "refused.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = follower.main(["--execute", "--output", str(output)])
    assert result == 2
    assert not output.exists()
    assert "missing execute attestations" in stdout.getvalue()

    with contextlib.redirect_stdout(io.StringIO()):
        result = follower.main(
            [
                "--execute",
                "--feet-loaded",
                "--harness",
                "--clear-area",
                "--operator-ready",
                "--confirmation",
                "wrong",
                "--output",
                str(output),
            ]
        )
    assert result == 2
    assert not output.exists()


def test_source_has_no_mode_write_low_level_arm_or_lateral_path():
    source = Path(follower.__file__).read_text(encoding="utf-8")
    assert "Set" + "FsmId" not in source
    assert "Set" + "FsmMode" not in source
    assert "rt/" + "lowcmd" not in source
    assert "rt/" + "arm_sdk" not in source
    assert "SetVelocity(vx, vy, omega" in source
    assert "command = (0.0, 0.0, math.copysign" in source
    assert "(FORWARD_SPEED_MPS, 0.0, 0.0)" in source
