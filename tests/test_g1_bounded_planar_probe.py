import contextlib
import io
import math
from pathlib import Path
import signal
import unittest
from unittest import mock

import g1_bounded_planar_probe as planar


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
    def __init__(self, *, fsm=501, mode=0, fail_motion_at=None):
        self.fsm = fsm
        self.mode = mode
        self.fail_motion_at = fail_motion_at
        self.calls = []
        self.motion_calls = 0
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
        if (vx, vy, omega) != (0.0, 0.0, 0.0):
            self.motion_calls += 1
            if self.motion_calls == self.fail_motion_at:
                return 9001
        return 0


class BoundedPlanarProbeTests(unittest.TestCase):
    def test_dry_run_is_sdk_and_network_side_effect_free(self):
        output = io.StringIO()
        with mock.patch.object(planar, "validate_interface") as interface_check, mock.patch.object(
            planar, "resolve_sdk_root"
        ) as sdk_root_check, mock.patch.object(
            planar, "load_sdk"
        ) as sdk_load, contextlib.redirect_stdout(output):
            result = planar.main(
                [
                    "--interface",
                    "not-real",
                    "--sdk-root",
                    "/not/a/sdk",
                    "--vy",
                    "0.08",
                    "--duration",
                    "0.6",
                ]
            )

        self.assertEqual(result, 0)
        interface_check.assert_not_called()
        sdk_root_check.assert_not_called()
        sdk_load.assert_not_called()
        self.assertIn("(+0.000, +0.080, +0.000)", output.getvalue())
        self.assertIn("[DRY RUN]", output.getvalue())

    def test_execute_requires_both_attestations_and_exact_confirmation(self):
        base = ["--vy", "0.08", "--execute"]
        cases = (
            base,
            base + ["--feet-loaded"],
            base + ["--feet-loaded", "--harness"],
            base
            + [
                "--feet-loaded",
                "--harness",
                "--confirmation",
                planar.CONFIRMATION + " ",
            ],
        )
        output = io.StringIO()
        with mock.patch.object(planar, "load_sdk") as sdk_load, contextlib.redirect_stdout(output):
            for argv in cases:
                with self.subTest(argv=argv):
                    self.assertEqual(planar.main(argv), 2)
        sdk_load.assert_not_called()
        self.assertIn(planar.CONFIRMATION, output.getvalue())

    def test_signed_axis_limits_norm_limit_duration_and_nonzero_requirement(self):
        self.assertEqual(
            planar.validate_motion(-0.06, 0.08, -0.30, 1.0),
            (-0.06, 0.08, -0.30, 1.0),
        )
        invalid = (
            (0.0, 0.0, 0.0, 0.6),
            (0.100001, 0.0, 0.0, 0.6),
            (-0.100001, 0.0, 0.0, 0.6),
            (0.0, 0.150001, 0.0, 0.6),
            (0.0, -0.150001, 0.0, 0.6),
            (0.10, 0.12, 0.0, 0.6),
            (0.0, 0.0, 0.300001, 0.6),
            (0.0, 0.0, -0.300001, 0.6),
            (0.0, 0.08, 0.0, 0.0),
            (0.0, 0.08, 0.0, 2.000001),
            (math.nan, 0.0, 0.0, 0.6),
            (0.0, math.inf, 0.0, 0.6),
            (0.0, 0.0, -math.inf, 0.6),
            (0.0, 0.08, 0.0, math.nan),
        )
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    planar.validate_motion(*values)

    def test_wrong_fsm_or_mode_is_refused_before_velocity_rpc(self):
        for client, message in (
            (FakeClient(fsm=802), "required FSM 501"),
            (FakeClient(mode=1), "static fsm_mode 0"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    planar.execute_bounded_planar(
                        client,
                        0.0,
                        0.08,
                        0.0,
                        0.6,
                        monotonic=lambda: 0.0,
                        sleep=lambda _seconds: None,
                    )
                self.assertEqual(client.calls, [])

    def test_lateral_probe_is_20hz_watchdog_with_exact_zero_bursts(self):
        client = FakeClient()
        clock = FakeClock()
        count = planar.execute_bounded_planar(
            client,
            0.0,
            0.08,
            0.0,
            0.6,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertEqual(count, 12)
        self.assertEqual(client.fsm_reads, 2)
        self.assertEqual(client.mode_reads, 2)
        self.assertEqual(len(client.calls), planar.STOP_REPETITIONS * 2 + count)
        leading = client.calls[: planar.STOP_REPETITIONS]
        motion = client.calls[planar.STOP_REPETITIONS : -planar.STOP_REPETITIONS]
        trailing = client.calls[-planar.STOP_REPETITIONS :]
        self.assertEqual(leading, [(0.0, 0.0, 0.0, 0.25)] * 5)
        self.assertEqual(motion, [(0.0, 0.08, 0.0, 0.25)] * 12)
        self.assertEqual(trailing, [(0.0, 0.0, 0.0, 0.25)] * 5)

    def test_combined_signed_command_is_forwarded_without_axis_changes(self):
        client = FakeClient()
        clock = FakeClock()
        count = planar.execute_bounded_planar(
            client,
            -0.06,
            0.08,
            -0.30,
            0.1,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertEqual(count, 2)
        self.assertEqual(
            client.calls[planar.STOP_REPETITIONS : -planar.STOP_REPETITIONS],
            [(-0.06, 0.08, -0.30, 0.25)] * 2,
        )

    def test_rpc_failure_still_sends_entire_final_zero_burst(self):
        client = FakeClient(fail_motion_at=2)
        clock = FakeClock()
        with self.assertRaisesRegex(RuntimeError, "9001"):
            planar.execute_bounded_planar(
                client,
                0.0,
                0.08,
                0.0,
                0.6,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )

        self.assertEqual(client.motion_calls, 2)
        self.assertEqual(
            client.calls[-planar.STOP_REPETITIONS :],
            [(0.0, 0.0, 0.0, 0.25)] * 5,
        )

    def test_second_fsm_check_failure_runs_final_zero_burst(self):
        class ModeChangingClient(FakeClient):
            def GetFsmMode(self):
                self.mode_reads += 1
                return 0, 0 if self.mode_reads == 1 else 1

        client = ModeChangingClient()
        with self.assertRaisesRegex(RuntimeError, "static fsm_mode 0"):
            planar.execute_bounded_planar(
                client,
                0.0,
                0.08,
                0.0,
                0.6,
                monotonic=lambda: 0.0,
                sleep=lambda _seconds: None,
            )

        self.assertEqual(client.motion_calls, 0)
        self.assertEqual(client.calls, [(0.0, 0.0, 0.0, 0.25)] * 10)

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
            "--vx",
            "0",
            "--vy",
            "0.08",
            "--omega",
            "0",
            "--duration",
            "0.6",
            "--execute",
            "--feet-loaded",
            "--harness",
            "--confirmation",
            planar.CONFIRMATION,
        ]
        previous = object()
        output = io.StringIO()
        with mock.patch.object(planar, "validate_interface", return_value="robot0"), mock.patch.object(
            planar, "resolve_sdk_root", return_value=Path("/verified")
        ), mock.patch.object(planar, "load_sdk", return_value=sdk) as sdk_load, mock.patch.object(
            planar, "execute_bounded_planar", return_value=12
        ) as execute, mock.patch.object(
            planar.signal, "getsignal", return_value=previous
        ), mock.patch.object(
            planar.signal, "signal"
        ) as set_signal, contextlib.redirect_stdout(output):
            result = planar.main(argv)

        self.assertEqual(result, 0)
        sdk_load.assert_called_once_with(Path("/verified"))
        channel_init.assert_called_once_with(0, "robot0")
        client.SetTimeout.assert_called_once_with(planar.RPC_TIMEOUT_SECONDS)
        client.Init.assert_called_once_with()
        execute.assert_called_once_with(client, 0.0, 0.08, 0.0, 0.6)
        self.assertEqual(set_signal.call_args_list[0].args[0], signal.SIGTERM)
        self.assertEqual(set_signal.call_args_list[-1], mock.call(signal.SIGTERM, previous))

    def test_source_contains_no_fsm_write_method(self):
        source = Path(planar.__file__).read_text(encoding="utf-8")
        self.assertNotIn("Set" + "FsmId", source)
        self.assertNotIn("Set" + "FsmMode", source)


if __name__ == "__main__":
    unittest.main()
