import ast
import contextlib
import io
import math
from pathlib import Path
import signal
import unittest
from unittest import mock

import g1_bounded_turn_smoke as turn


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeClient:
    def __init__(self, *, fsm=501, mode=0, fail_turn_at=None):
        self.fsm = fsm
        self.mode = mode
        self.fail_turn_at = fail_turn_at
        self.calls = []
        self.turn_calls = 0
        self.fsm_reads = 0
        self.mode_reads = 0

    def GetFsmId(self):
        self.fsm_reads += 1
        return 0, self.fsm

    def GetFsmMode(self):
        self.mode_reads += 1
        return 0, self.mode

    def SetVelocity(self, vx, vy, omega, duration):
        self.calls.append((vx, vy, omega, duration))
        if omega > 0.0:
            self.turn_calls += 1
            if self.turn_calls == self.fail_turn_at:
                return 9001
        return 0


class BoundedTurnSmokeTests(unittest.TestCase):
    def test_dry_run_is_sdk_and_network_side_effect_free(self):
        output = io.StringIO()
        with mock.patch.object(turn, "validate_interface") as interface_check, mock.patch.object(
            turn, "resolve_sdk_root"
        ) as sdk_root_check, mock.patch.object(
            turn, "load_sdk"
        ) as sdk_load, contextlib.redirect_stdout(output):
            result = turn.main(["--interface", "not-real", "--sdk-root", "/not/a/sdk"])

        self.assertEqual(result, 0)
        interface_check.assert_not_called()
        sdk_root_check.assert_not_called()
        sdk_load.assert_not_called()
        self.assertIn("[DRY RUN]", output.getvalue())

    def test_execute_requires_both_attestations_and_exact_confirmation(self):
        cases = (
            ["--execute"],
            ["--execute", "--feet-loaded"],
            ["--execute", "--feet-loaded", "--harness"],
            [
                "--execute",
                "--feet-loaded",
                "--harness",
                "--confirmation",
                "G1 BOUNDED LEFT TURN ",
            ],
        )
        output = io.StringIO()
        with mock.patch.object(turn, "load_sdk") as sdk_load, contextlib.redirect_stdout(output):
            for argv in cases:
                with self.subTest(argv=argv):
                    self.assertEqual(turn.main(argv), 2)
        sdk_load.assert_not_called()
        self.assertIn(turn.CONFIRMATION, output.getvalue())

    def test_initial_turn_limits_reject_right_zero_nonfinite_and_over_cap(self):
        self.assertEqual(turn.validate_turn(0.18, 1.0), (0.18, 1.0))
        invalid = (
            (0.0, 0.5),
            (-0.01, 0.5),
            (0.180001, 0.5),
            (math.nan, 0.5),
            (math.inf, 0.5),
            (0.12, 0.0),
            (0.12, -0.1),
            (0.12, 1.000001),
            (0.12, math.nan),
            (0.12, math.inf),
        )
        for omega, duration in invalid:
            with self.subTest(omega=omega, duration=duration):
                with self.assertRaises(ValueError):
                    turn.validate_turn(omega, duration)

    def test_wrong_fsm_or_mode_is_refused_before_any_velocity_rpc(self):
        for client, message in (
            (FakeClient(fsm=802), "required FSM 501"),
            (FakeClient(mode=1), "static fsm_mode 0"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    turn.execute_bounded_left_turn(
                        client,
                        0.12,
                        0.5,
                        monotonic=lambda: 0.0,
                        sleep=lambda _seconds: None,
                    )
                self.assertEqual(client.calls, [])

    def test_turn_is_yaw_only_20hz_watchdog_with_exact_zero_bursts(self):
        client = FakeClient()
        clock = FakeClock()
        count = turn.execute_bounded_left_turn(
            client,
            0.18,
            1.0,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertEqual(count, 20)
        self.assertEqual(client.fsm_reads, 2)
        self.assertEqual(client.mode_reads, 2)
        self.assertEqual(len(client.calls), turn.STOP_REPETITIONS * 2 + count)
        leading = client.calls[: turn.STOP_REPETITIONS]
        motion = client.calls[turn.STOP_REPETITIONS : -turn.STOP_REPETITIONS]
        trailing = client.calls[-turn.STOP_REPETITIONS :]
        self.assertEqual(leading, [(0.0, 0.0, 0.0, 0.25)] * 5)
        self.assertEqual(trailing, [(0.0, 0.0, 0.0, 0.25)] * 5)
        self.assertEqual(motion, [(0.0, 0.0, 0.18, 0.25)] * 20)

    def test_turn_rpc_failure_still_sends_entire_final_zero_burst(self):
        client = FakeClient(fail_turn_at=2)
        clock = FakeClock()
        with self.assertRaisesRegex(RuntimeError, "9001"):
            turn.execute_bounded_left_turn(
                client,
                0.12,
                0.5,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )

        self.assertEqual(client.turn_calls, 2)
        self.assertEqual(
            client.calls[-turn.STOP_REPETITIONS :],
            [(0.0, 0.0, 0.0, 0.25)] * 5,
        )

    def test_main_uses_lazy_sdk_and_restores_sigterm_handler(self):
        client = FakeClient()
        client.SetTimeout = mock.Mock()
        client.Init = mock.Mock()
        channel_init = mock.Mock()
        sdk = {
            "origin": Path("/verified/unitree_sdk2py/__init__.py"),
            "ChannelFactoryInitialize": channel_init,
            "LocoClient": mock.Mock(return_value=client),
        }
        argv = [
            "--interface",
            "robot0",
            "--sdk-root",
            "/verified",
            "--execute",
            "--feet-loaded",
            "--harness",
            "--confirmation",
            turn.CONFIRMATION,
        ]
        previous = object()
        output = io.StringIO()
        with mock.patch.object(turn, "validate_interface", return_value="robot0"), mock.patch.object(
            turn, "resolve_sdk_root", return_value=Path("/verified")
        ), mock.patch.object(turn, "load_sdk", return_value=sdk) as sdk_load, mock.patch.object(
            turn, "execute_bounded_left_turn", return_value=10
        ) as execute, mock.patch.object(
            turn.signal, "getsignal", return_value=previous
        ), mock.patch.object(
            turn.signal, "signal"
        ) as set_signal, contextlib.redirect_stdout(output):
            result = turn.main(argv)

        self.assertEqual(result, 0)
        sdk_load.assert_called_once_with(Path("/verified"))
        channel_init.assert_called_once_with(0, "robot0")
        client.SetTimeout.assert_called_once_with(turn.RPC_TIMEOUT_SECONDS)
        client.Init.assert_called_once_with()
        execute.assert_called_once_with(client, 0.12, 0.5)
        self.assertEqual(set_signal.call_args_list[0].args[0], signal.SIGTERM)
        self.assertEqual(set_signal.call_args_list[-1], mock.call(signal.SIGTERM, previous))

    def test_source_has_only_literal_zero_forward_and_lateral_velocity(self):
        source = Path(turn.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        velocity_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "SetVelocity"
        ]
        self.assertEqual(len(velocity_calls), 1)
        for call in velocity_calls:
            self.assertGreaterEqual(len(call.args), 4)
            for axis_argument in call.args[:2]:
                self.assertIsInstance(axis_argument, ast.Constant)
                self.assertEqual(float(axis_argument.value), 0.0)

        attribute_names = {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        self.assertNotIn("SetFsmId", attribute_names)
        self.assertNotIn("SetFsmMode", attribute_names)


if __name__ == "__main__":
    unittest.main()
