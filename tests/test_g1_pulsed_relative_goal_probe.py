import contextlib
import io
import math
from pathlib import Path
from unittest import mock

import pytest

import g1_pulsed_relative_goal_probe as pulse


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


class FakeClient:
    def __init__(self, mode=0):
        self.mode = mode
        self.calls = []
        self.current = (0.0, 0.0, 0.0)

    def GetFsmId(self):
        return 0, 501

    def GetFsmMode(self):
        return 0, self.mode

    def SetVelocity(self, vx, vy, omega, duration):
        self.current = (vx, vy, omega)
        self.calls.append((vx, vy, omega, duration))
        return 0


class DynamicSource:
    """Simple deterministic plant: commanded velocity becomes odom velocity."""

    def __init__(self, clock, client, *, gain=1.0, drift_y=0.0):
        self.clock = clock
        self.client = client
        self.gain = gain
        self.drift_y = drift_y
        self.latest = None
        self.fatal_error = None
        self.sequence = 0
        self.stamp = 0
        self.x = 0.0
        self.y = 0.0
        self.last_time = clock.monotonic()

    def poll(self, _timeout):
        now = self.clock.monotonic()
        elapsed = now - self.last_time
        self.last_time = now
        vx, vy, _ = self.client.current
        self.x += vx * elapsed * self.gain
        self.y += (vy * self.gain + (self.drift_y if vx or vy else 0.0)) * elapsed
        self.sequence += 1
        self.stamp += 100_000_000
        self.latest = pulse.Pose2D(
            self.x, self.y, 0.0, self.stamp, now, self.sequence
        )

    def publisher_count(self):
        return 1


def new_trace():
    return {"samples": [], "pulses": []}


def body_metrics(x_error, y_error):
    return pulse.ControlMetrics(
        remaining_m=math.hypot(x_error, y_error),
        body_error_x_m=x_error,
        body_error_y_m=y_error,
        displacement_m=0.0,
        cross_track_m=abs(y_error),
        yaw_drift_rad=0.0,
    )


def test_request_caps_and_default_are_valid():
    assert pulse.validate_request(0.25, 0.0, 20.0, 0.75, 3) == (
        0.25,
        0.0,
        20.0,
        0.75,
        3,
    )
    for values in (
        (0.31, 0.0, 20.0, 0.75, 3),
        (0.25, 0.0, 20.1, 0.75, 3),
        (0.25, 0.0, 20.0, 0.30, 3),
        (0.25, 0.0, 20.0, 0.70, 3),
        (0.25, 0.0, 20.0, 0.75, 4),
    ):
        with pytest.raises(ValueError):
            pulse.validate_request(*values)


def test_pulse_velocity_uses_exactly_one_dominant_axis():
    geometry = pulse.continuous.latch_goal(
        pulse.Pose2D(0.0, 0.0, 0.0, 1, 0.0, 1), 0.25, 0.10
    )
    command = pulse.pulse_velocity(
        pulse.continuous.control_metrics(geometry, geometry.start)
    )
    assert command == (pulse.PULSE_SPEED_MPS, 0.0, 0.0)

    lateral = pulse.continuous.latch_goal(geometry.start, 0.0, 0.25)
    command = pulse.pulse_velocity(
        pulse.continuous.control_metrics(lateral, lateral.start)
    )
    assert command == (0.0, pulse.MAX_ABS_LATERAL_MPS, 0.0)

    forward = pulse.continuous.latch_goal(geometry.start, 0.25, 0.0)
    command = pulse.pulse_velocity(
        pulse.continuous.control_metrics(forward, forward.start)
    )
    assert command == (pulse.PULSE_SPEED_MPS, 0.0, 0.0)


def test_duration_uses_active_axis_error_and_lateral_minimum():
    assert pulse.select_pulse_duration(body_metrics(0.25, 0.0), 0.75) == pytest.approx(
        0.75
    )
    assert pulse.select_pulse_duration(body_metrics(0.09, 0.0), 0.75) == pytest.approx(
        0.45
    )
    assert pulse.select_pulse_duration(body_metrics(0.01, 0.09), 0.75) == pytest.approx(
        pulse.MIN_LATERAL_PULSE_SECONDS
    )
    assert pulse.select_pulse_duration(body_metrics(0.06, 0.0), 0.75) == 0.0


def test_live_backward_residual_is_split_into_x_then_lateral_pulses():
    # After live backward pulse 1: x=-0.126 m, y=+0.102 m.  The old controller
    # emitted a diagonal (-0.155,+0.126) pulse.  The revised plan finishes x
    # first, then gives the dominant lateral residual a full 0.75 s pulse.
    after_pulse_one = body_metrics(-0.126, 0.102)
    assert pulse.dominant_error_axis(after_pulse_one) == "x"
    assert pulse.pulse_velocity(after_pulse_one) == (-0.20, 0.0, 0.0)
    assert pulse.select_pulse_duration(after_pulse_one, 0.75) == pytest.approx(0.63)

    lateral_residual = body_metrics(-0.050, 0.111)
    assert pulse.dominant_error_axis(lateral_residual) == "y"
    assert pulse.pulse_velocity(lateral_residual) == (0.0, 0.15, 0.0)
    assert pulse.select_pulse_duration(lateral_residual, 0.75) == pytest.approx(0.75)


def test_execute_uses_motion_pulses_then_settled_decisions_and_succeeds():
    clock = FakeClock()
    client = FakeClient()
    source = DynamicSource(clock, client)
    trace = new_trace()
    result = pulse.execute_pulsed_goal(
        client,
        source,
        0.25,
        0.0,
        20.0,
        0.75,
        3,
        trace,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert result["status"] == "success"
    assert 1 <= result["pulse_count"] <= 3
    assert result["final_metrics"].remaining_m <= pulse.GOAL_TOLERANCE_M
    assert trace["pulses"]
    assert all(sample["command"]["omega"] == 0.0 for sample in trace["samples"])
    decisions = [sample for sample in trace["samples"] if sample["decision_eligible"]]
    assert decisions
    assert all(sample["phase"].endswith("_evaluation") for sample in decisions)
    motion = [sample for sample in trace["samples"] if sample["phase"] == "motion_pulse"]
    assert motion and not any(sample["decision_eligible"] for sample in motion)
    assert all(
        (abs(sample["command"]["vx"]) == pytest.approx(pulse.PULSE_SPEED_MPS)
         and sample["command"]["vy"] == 0.0)
        or (sample["command"]["vx"] == 0.0
            and abs(sample["command"]["vy"]) == pytest.approx(pulse.MAX_ABS_LATERAL_MPS))
        for sample in motion
    )
    assert all(
        not (sample["command"]["vx"] and sample["command"]["vy"])
        for sample in motion
    )
    assert client.calls[-pulse.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, pulse.WATCHDOG_SECONDS)
    ] * pulse.planar.STOP_REPETITIONS


def test_two_no_progress_pulses_abort_and_still_end_zero():
    clock = FakeClock()
    client = FakeClient()
    source = DynamicSource(clock, client, gain=0.0)
    trace = new_trace()
    with pytest.raises(pulse.SafetyAbort, match="stalled across 2 settled pulses"):
        pulse.execute_pulsed_goal(
            client,
            source,
            0.25,
            0.0,
            20.0,
            0.75,
            3,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert len(trace["pulses"]) == 2
    assert client.calls[-pulse.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, pulse.WATCHDOG_SECONDS)
    ] * pulse.planar.STOP_REPETITIONS


def test_cross_track_guard_aborts_motion_before_second_goal_decision():
    clock = FakeClock()
    client = FakeClient()
    source = DynamicSource(clock, client, drift_y=0.40)
    trace = new_trace()
    with pytest.raises(pulse.SafetyAbort, match="cross-track"):
        pulse.execute_pulsed_goal(
            client,
            source,
            0.25,
            0.0,
            20.0,
            0.75,
            3,
            trace,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    assert client.calls[-pulse.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, pulse.WATCHDOG_SECONDS)
    ] * pulse.planar.STOP_REPETITIONS


def test_dry_run_opens_no_ros_sdk_lock_or_trace(tmp_path):
    output = tmp_path / "must_not_exist.json"
    stdout = io.StringIO()
    with mock.patch.object(
        pulse.continuous, "RosOdomSource", side_effect=AssertionError("ROS opened")
    ), mock.patch.object(
        pulse.planar, "load_sdk", side_effect=AssertionError("SDK loaded")
    ), mock.patch.object(
        pulse.continuous,
        "CommandOwnerLock",
        side_effect=AssertionError("lock opened"),
    ), contextlib.redirect_stdout(stdout):
        result = pulse.main(["--output", str(output)])
    assert result == 0
    assert not output.exists()
    assert "No ROS/Unitree SDK import" in stdout.getvalue()


def test_execute_attestation_and_source_are_fail_closed(tmp_path):
    output = tmp_path / "refused.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = pulse.main(["--execute", "--output", str(output)])
    assert result == 2
    assert not output.exists()
    source = Path(pulse.__file__).read_text(encoding="utf-8")
    assert "Set" + "FsmId" not in source
    assert "Set" + "FsmMode" not in source
    assert "rt/" + "lowcmd" not in source
    assert "rt/" + "arm_sdk" not in source
