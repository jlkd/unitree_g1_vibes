import contextlib
import io
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import g1_relative_goal_probe as goal


def pose(x=0.0, y=0.0, yaw=0.0, stamp=1, received=0.0, sequence=1):
    return goal.Pose2D(x, y, yaw, stamp, received, sequence)


def odom_message(*, x=0.0, y=0.0, yaw=0.0, stamp=1, frame="odom_lio", child="base_footprint"):
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame,
            stamp=SimpleNamespace(sec=stamp // 1_000_000_000, nanosec=stamp % 1_000_000_000),
        ),
        child_frame_id=child,
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y),
                orientation=SimpleNamespace(
                    x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0)
                ),
            )
        ),
    )


def test_goal_validation_and_stage_one_caps():
    assert goal.validate_goal(0.25, 0.0, 8.0) == (0.25, 0.0, 8.0)
    for values in ((0.31, 0.0, 8.0), (0.04, 0.0, 8.0), (0.25, 0.0, 8.1)):
        with pytest.raises(ValueError):
            goal.validate_goal(*values)


def test_goal_latch_and_body_error_respect_start_yaw():
    start = pose(x=1.0, y=2.0, yaw=math.pi / 2.0)
    geometry = goal.latch_goal(start, 0.25, 0.10)
    assert geometry.target_x == pytest.approx(0.90)
    assert geometry.target_y == pytest.approx(2.25)
    metrics = goal.control_metrics(geometry, start)
    assert metrics.body_error_x_m == pytest.approx(0.25)
    assert metrics.body_error_y_m == pytest.approx(0.10)


def test_velocity_is_norm_limited_and_never_commands_yaw():
    geometry = goal.latch_goal(pose(), 0.25, 0.10)
    velocity = goal.proportional_velocity(goal.control_metrics(geometry, pose()))
    assert math.hypot(*velocity[:2]) == pytest.approx(goal.MAX_SPEED_MPS)
    assert velocity[2] == 0.0


def test_velocity_respects_separately_verified_lateral_cap():
    geometry = goal.latch_goal(pose(), 0.0, 0.25)
    velocity = goal.proportional_velocity(goal.control_metrics(geometry, pose()))
    assert abs(velocity[1]) <= goal.MAX_ABS_LATERAL_MPS
    assert math.hypot(*velocity[:2]) <= goal.MAX_SPEED_MPS


def test_tracker_requires_exact_frames_finite_pose_and_rejects_jumps():
    tracker = goal.OdomTracker()
    tracker.accept(odom_message(frame="map"), 0.0)
    assert "expected 'odom_lio'" in tracker.fatal_error

    tracker = goal.OdomTracker()
    tracker.accept(odom_message(stamp=1), 0.0)
    assert tracker.latest is not None
    tracker.accept(odom_message(x=0.11, stamp=2), 0.1)
    assert "pose jump" in tracker.fatal_error

    tracker = goal.OdomTracker()
    tracker.accept(odom_message(stamp=1), 0.0)
    tracker.accept(odom_message(yaw=math.radians(13), stamp=2), 0.1)
    assert "yaw jump" in tracker.fatal_error


def test_tracker_allows_a_narrow_caller_specific_pose_jump_limit():
    tracker = goal.OdomTracker(max_pose_jump_m=0.15)
    tracker.accept(odom_message(stamp=1), 0.0)
    tracker.accept(odom_message(x=0.104, stamp=2), 0.1)

    assert tracker.fatal_error is None
    assert tracker.latest is not None
    assert tracker.latest.x == pytest.approx(0.104)

    tracker.accept(odom_message(x=0.26, stamp=3), 0.2)
    assert "exceeds 0.15 m" in tracker.fatal_error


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

    def GetFsmId(self):
        return 0, 501

    def GetFsmMode(self):
        return 0, self.mode

    def SetVelocity(self, vx, vy, omega, duration):
        self.calls.append((vx, vy, omega, duration))
        return 0


class ScriptedSource:
    def __init__(self, clock, positions):
        self.clock = clock
        self.positions = list(positions)
        self.index = -1
        self.latest = None
        self.fatal_error = None

    def poll(self, _timeout):
        self.index += 1
        x = self.positions[min(self.index, len(self.positions) - 1)]
        self.latest = pose(
            x=x,
            stamp=self.index + 1,
            received=self.clock.monotonic(),
            sequence=self.index + 1,
        )

    def publisher_count(self):
        return 1


def test_closed_loop_reaches_forward_goal_and_always_commands_zero_yaw():
    clock = FakeClock()
    # First two zeros cover initial wait and post-stop goal latch. Thereafter the
    # fake plant advances and then remains within the 7 cm completion radius.
    source = ScriptedSource(clock, [0.0, 0.0, 0.02, 0.05, 0.08, 0.11, 0.14, 0.18, 0.19])
    client = FakeClient()
    trace = {"samples": []}
    result = goal.execute_relative_goal(
        client,
        source,
        0.25,
        0.0,
        8.0,
        trace,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert result["status"] == "success"
    assert result["final_metrics"].remaining_m <= goal.GOAL_TOLERANCE_M
    assert all(call[2] == 0.0 for call in client.calls)
    assert client.calls[-goal.planar.STOP_REPETITIONS :] == [
        (0.0, 0.0, 0.0, 0.25)
    ] * goal.planar.STOP_REPETITIONS


def test_runtime_fsm_allows_zero_and_one_only():
    assert goal.require_running_fsm(FakeClient(0)) == (501, 0)
    assert goal.require_running_fsm(FakeClient(1)) == (501, 1)
    with pytest.raises(goal.SafetyAbort, match="outside"):
        goal.require_running_fsm(FakeClient(2))


def test_dry_run_opens_no_ros_sdk_lock_or_trace(tmp_path):
    output = tmp_path / "must_not_exist.json"
    stdout = io.StringIO()
    with mock.patch.object(goal, "RosOdomSource", side_effect=AssertionError("ROS opened")), mock.patch.object(
        goal.planar, "load_sdk", side_effect=AssertionError("SDK loaded")
    ), mock.patch.object(goal, "CommandOwnerLock", side_effect=AssertionError("lock opened")), contextlib.redirect_stdout(stdout):
        result = goal.main(
            ["--forward", "0.25", "--left", "0", "--output", str(output)]
        )
    assert result == 0
    assert not output.exists()
    assert "No ROS/Unitree SDK import" in stdout.getvalue()


def test_execute_requires_all_attestations_and_exact_token(tmp_path):
    output = tmp_path / "refused.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = goal.main(["--execute", "--output", str(output)])
    assert result == 2
    assert not output.exists()
    assert "missing execute attestations" in stdout.getvalue()


def test_trace_writer_is_non_overwriting(tmp_path):
    path = tmp_path / "trace.json"
    goal._write_trace(path, {"status": "one"})
    with pytest.raises(FileExistsError):
        goal._write_trace(path, {"status": "two"})
    assert json_load(path)["status"] == "one"


def json_load(path: Path):
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def test_source_contains_no_mode_write_arm_or_lowcmd_path():
    source = Path(goal.__file__).read_text(encoding="utf-8")
    assert "Set" + "FsmId" not in source
    assert "Set" + "FsmMode" not in source
    assert "rt/" + "lowcmd" not in source
    assert "rt/" + "arm_sdk" not in source
