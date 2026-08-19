import contextlib
import io
import math
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import g1_waist_calibration_test as control


class Motor:
    def __init__(self):
        self.mode = -7
        self.q = self.dq = self.tau = self.kp = self.kd = 123.0


class Message:
    def __init__(self):
        self.mode_machine = -9
        self.crc = 0
        self.motor_cmd = [Motor() for _ in range(35)]


def robot_state(
    *,
    q=(0.0,) * 17,
    dq=(0.0,) * 17,
    tau=(0.0,) * 17,
    mode_machine=11,
    age=0.0,
):
    return control.RobotState(
        upper_q=tuple(q),
        upper_dq=tuple(dq),
        upper_tau=tuple(tau),
        all_q=(0.0,) * 29,
        all_dq=(0.0,) * 29,
        mode_machine=mode_machine,
        timestamp=time.monotonic() - age,
    )


class StaticMonitor:
    def __init__(self, state):
        self.state = state

    def get(self):
        return self.state


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


class RecordingPublisher:
    def __init__(self):
        self.weights = []
        self.targets = []

    def Write(self, message, _timeout):
        self.weights.append(message.motor_cmd[control.WEIGHT_SLOT].q)
        self.targets.append(
            tuple(message.motor_cmd[joint].q for joint in control.UPPER_BODY_JOINTS)
        )
        return True


class WaistCalibrationTests(unittest.TestCase):
    def test_fixed_sequence_and_one_axis_targets(self):
        baseline = tuple(index / 1000.0 for index in range(17))
        phases = control.build_calibration_phases(baseline)
        self.assertEqual(len(phases), 12)
        expected = []
        for joint in control.WAIST_JOINTS:
            expected.extend(
                [
                    (joint, "positive"),
                    (joint, "baseline"),
                    (joint, "negative"),
                    (joint, "baseline"),
                ]
            )
        self.assertEqual(
            [(phase.joint, phase.label.rsplit(" ", 1)[1]) for phase in phases],
            expected,
        )

        for phase in phases:
            changed = [
                joint
                for local, joint in enumerate(control.UPPER_BODY_JOINTS)
                if phase.target_upper_q[local] != baseline[local]
            ]
            suffix = phase.label.rsplit(" ", 1)[1]
            if suffix == "baseline":
                self.assertEqual(changed, [])
            else:
                self.assertEqual(changed, [phase.joint])
                sign = 1.0 if suffix == "positive" else -1.0
                actual = phase.target_upper_q[phase.joint - 12] - baseline[phase.joint - 12]
                self.assertAlmostEqual(actual, sign * control.AXIS_DELTA_RAD[phase.joint])
            self.assertEqual(phase.hold_seconds, 0.3)
        self.assertEqual(phases[-1].target_upper_q, baseline)

    def test_paths_obey_speed_step_and_exact_endpoints(self):
        baseline = (0.0,) * 17
        phases = control.build_calibration_phases(baseline)
        previous = baseline
        for phase in phases:
            self.assertEqual(phase.path[0], previous)
            self.assertEqual(phase.path[-1], phase.target_upper_q)
            peak_step = max(
                abs(a - b)
                for before, after in zip(phase.path, phase.path[1:])
                for a, b in zip(before, after)
            )
            self.assertLessEqual(peak_step, control.MAX_COMMAND_STEP_RAD)
            self.assertLessEqual(
                peak_step / control.CONTROL_DT,
                control.MAX_COMMAND_SPEED_RAD_S + 1e-12,
            )
            previous = phase.target_upper_q
        self.assertAlmostEqual(phases[0].duration, 2.7)
        self.assertAlmostEqual(phases[4].duration, 1.1)
        self.assertAlmostEqual(phases[8].duration, 1.1)

    def test_ownership_acquisition_uses_squared_ramp_at_one_pose(self):
        clock = FakeClock()
        baseline = tuple(index / 1000.0 for index in range(17))

        class FreshMonitor:
            def get(self):
                return control.RobotState(
                    upper_q=baseline,
                    upper_dq=(0.0,) * 17,
                    upper_tau=(0.0,) * 17,
                    all_q=(0.0,) * 29,
                    all_dq=(0.0,) * 29,
                    mode_machine=11,
                    timestamp=clock.now,
                )

        publisher = RecordingPublisher()
        with mock.patch.object(control.time, "monotonic", clock.monotonic), mock.patch.object(
            control.time, "sleep", clock.sleep
        ):
            control.acquire_ownership(
                baseline,
                publisher=publisher,
                message=Message(),
                crc=SimpleNamespace(Crc=lambda _message: 1),
                monitor=FreshMonitor(),
                baseline_mode_machine=11,
                baseline_tau=(0.0, 0.0, 0.0),
                stop_event=SimpleNamespace(is_set=lambda: False),
                duration=2.0,
            )

        steps = math.ceil(2.0 * control.CONTROL_HZ)
        expected = [(step / steps) ** 2 for step in range(steps + 1)]
        self.assertEqual(publisher.weights, expected)
        self.assertEqual(publisher.weights[0], 0.0)
        self.assertEqual(publisher.weights[-1], 1.0)
        self.assertTrue(
            all(a <= b for a, b in zip(publisher.weights, publisher.weights[1:]))
        )
        self.assertTrue(all(target == baseline for target in publisher.targets))
        self.assertAlmostEqual(clock.now, 2.0)

    def test_ownership_ramp_keeps_speed_abort_without_another_write(self):
        clock = FakeClock()
        calls = 0

        class SpeedSpikeMonitor:
            def get(self):
                nonlocal calls
                calls += 1
                dq = [0.0] * 17
                if calls > 1:
                    dq[control.WAIST_PITCH - 12] = 0.656
                return control.RobotState(
                    upper_q=(0.0,) * 17,
                    upper_dq=tuple(dq),
                    upper_tau=(0.0,) * 17,
                    all_q=(0.0,) * 29,
                    all_dq=(0.0,) * 29,
                    mode_machine=11,
                    timestamp=clock.now,
                )

        publisher = RecordingPublisher()
        with mock.patch.object(control.time, "monotonic", clock.monotonic), mock.patch.object(
            control.time, "sleep", clock.sleep
        ):
            with self.assertRaisesRegex(RuntimeError, "waist_pitch feedback speed"):
                control.acquire_ownership(
                    (0.0,) * 17,
                    publisher=publisher,
                    message=Message(),
                    crc=SimpleNamespace(Crc=lambda _message: 1),
                    monitor=SpeedSpikeMonitor(),
                    baseline_mode_machine=11,
                    baseline_tau=(0.0, 0.0, 0.0),
                    stop_event=SimpleNamespace(is_set=lambda: False),
                    duration=2.0,
                )
        self.assertEqual(publisher.weights, [0.0])

    def test_fixed_envelope_and_limit_margin_are_enforced(self):
        baseline = [0.0] * 17
        with self.assertRaisesRegex(ValueError, "not a waist"):
            control.build_axis_target(baseline, 15, 0.01)
        with self.assertRaisesRegex(ValueError, "fixed calibration envelope"):
            control.build_axis_target(
                baseline,
                control.WAIST_YAW,
                math.radians(5.01),
            )
        baseline[control.WAIST_ROLL - 12] = (
            control.JOINT_LIMITS_RAD[control.WAIST_ROLL][1]
            - control.TARGET_LIMIT_MARGIN_RAD
            + 0.001
        )
        with self.assertRaisesRegex(ValueError, "waist_roll"):
            control.build_calibration_phases(baseline)

    def test_message_holds_every_upper_slot_and_never_touches_legs(self):
        message = Message()
        leg_before = [vars(motor).copy() for motor in message.motor_cmd[:12]]
        trailing_before = [vars(motor).copy() for motor in message.motor_cmd[30:]]
        target = tuple(index / 100.0 for index in range(17))
        control.configure_message(message, target, 0.4)

        self.assertEqual(message.mode_machine, -9)
        self.assertEqual([vars(motor) for motor in message.motor_cmd[:12]], leg_before)
        self.assertEqual([vars(motor) for motor in message.motor_cmd[30:]], trailing_before)
        self.assertEqual(
            tuple(message.motor_cmd[joint].q for joint in control.UPPER_BODY_JOINTS),
            target,
        )
        for joint in control.UPPER_BODY_JOINTS:
            command = message.motor_cmd[joint]
            self.assertEqual(command.mode, -7)
            self.assertEqual((command.dq, command.tau), (0.0, 0.0))
            self.assertEqual((command.kp, command.kd), (60.0, 1.5))
        self.assertAlmostEqual(message.motor_cmd[control.WEIGHT_SLOT].q, 0.4)

    def test_dry_run_does_not_validate_interface_or_sdk(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = control.main(
                ["--interface", "not-real", "--sdk-root", "/not/a/sdk"]
            )
        self.assertEqual(result, 0)
        text = output.getvalue()
        self.assertIn("[DRY RUN]", text)
        self.assertIn("yaw", text)
        self.assertIn("legs 0..11 untouched", text)

    def test_ownership_smoke_option_is_explicit_in_dry_run(self):
        args = control.parse_args(["--ownership-smoke-test"])
        self.assertTrue(args.ownership_smoke_test)
        self.assertFalse(args.execute)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = control.main(
                [
                    "--ownership-smoke-test",
                    "--interface",
                    "not-real",
                    "--sdk-root",
                    "/not/a/sdk",
                ]
            )
        self.assertEqual(result, 0)
        text = output.getvalue()
        self.assertIn("OWNERSHIP-ONLY", text)
        self.assertIn("all waist target phases skipped", text)
        self.assertNotIn("waist_yaw   : +5.0", text)
        self.assertIn("[DRY RUN]", text)

    def test_fsm_gate_requires_exact_four_and_static_mode(self):
        good = SimpleNamespace(GetFsmId=lambda: (0, 4), GetFsmMode=lambda: (0, 0))
        self.assertEqual(control.verify_factory_fsm(good), (4, 0))

        wrong_fsm = SimpleNamespace(
            GetFsmId=lambda: (0, 500), GetFsmMode=lambda: (0, 0)
        )
        with self.assertRaisesRegex(RuntimeError, "FSM 4 is required"):
            control.verify_factory_fsm(wrong_fsm)

        moving = SimpleNamespace(GetFsmId=lambda: (0, 4), GetFsmMode=lambda: (0, 1))
        with self.assertRaisesRegex(RuntimeError, "static factory"):
            control.verify_factory_fsm(moving)

    def test_factory_context_requires_ai_ownership(self):
        loco = SimpleNamespace(GetFsmId=lambda: (0, 4), GetFsmMode=lambda: (0, 0))
        control.verify_factory_context(
            SimpleNamespace(CheckMode=lambda: (0, {"name": "ai"})), loco
        )
        with self.assertRaisesRegex(RuntimeError, "ai motion ownership"):
            control.verify_factory_context(
                SimpleNamespace(CheckMode=lambda: (0, {"name": "normal"})), loco
            )

    def test_feedback_freshness_mode_and_speed_guards(self):
        good = StaticMonitor(robot_state())
        self.assertEqual(control.require_fresh_state(good, 11).mode_machine, 11)

        with self.assertRaisesRegex(RuntimeError, "stale"):
            control.require_fresh_state(
                StaticMonitor(robot_state(age=control.MAX_FEEDBACK_AGE_S + 0.02))
            )
        with self.assertRaisesRegex(RuntimeError, "mode_machine changed"):
            control.require_fresh_state(good, 12)

        dq = [0.0] * 17
        dq[control.WAIST_PITCH - 12] = control.MAX_OBSERVED_WAIST_SPEED_RAD_S + 0.01
        with self.assertRaisesRegex(RuntimeError, "feedback speed is too high"):
            control.require_fresh_state(StaticMonitor(robot_state(dq=dq)))

    def test_tracking_and_waist_torque_guards(self):
        commanded = (0.0,) * 17
        control.guard_tracking(robot_state(), commanded, (0.0, 0.0, 0.0), 1.0)

        q = [0.0] * 17
        q[control.WAIST_YAW - 12] = control.MAX_TRACKING_ERROR_RAD + 0.01
        with self.assertRaisesRegex(RuntimeError, "tracking error"):
            control.guard_tracking(
                robot_state(q=q), commanded, (0.0, 0.0, 0.0), 1.0
            )

        tau = [0.0] * 17
        tau[control.WAIST_ROLL - 12] = (
            control.MAX_WAIST_TORQUE_RISE_NM[control.WAIST_ROLL] + 0.1
        )
        with self.assertRaisesRegex(RuntimeError, "torque guard"):
            control.guard_tracking(
                robot_state(tau=tau), commanded, (0.0, 0.0, 0.0), 1.0
            )

    def test_emergency_release_is_one_weight_zero_write(self):
        class Publisher:
            def __init__(self):
                self.weights = []

            def Write(self, message, timeout):
                self.weights.append((message.motor_cmd[control.WEIGHT_SLOT].q, timeout))
                return True

        publisher = Publisher()
        message = Message()
        crc = SimpleNamespace(Crc=lambda _message: 1234)
        control.emergency_release(
            publisher,
            message,
            crc,
            (0.0,) * len(control.UPPER_BODY_JOINTS),
        )
        self.assertEqual(publisher.weights, [(0.0, 0.05)])
        self.assertEqual(message.crc, 1234)

    def test_missing_factory_arm_service_fails_closed(self):
        client = SimpleNamespace(ServiceList=lambda: (0, []))
        with self.assertRaisesRegex(RuntimeError, "not listed"):
            control.require_factory_arm_service_status(client)


if __name__ == "__main__":
    unittest.main()
