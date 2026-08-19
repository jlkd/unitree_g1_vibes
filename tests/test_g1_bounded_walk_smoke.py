import contextlib
import io
import math
from pathlib import Path
import unittest
from unittest import mock

import g1_bounded_walk_smoke as walk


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
    def __init__(self, *, fsm=501, mode=0, fail_forward_at=None, stop_codes=None):
        self.fsm = fsm
        self.mode = mode
        self.fail_forward_at = fail_forward_at
        self.stop_codes = list(stop_codes or [])
        self.calls = []
        self.forward_calls = 0

    def GetFsmId(self):
        return 0, self.fsm

    def GetFsmMode(self):
        return 0, self.mode

    def SetVelocity(self, vx, vy, omega, duration):
        self.calls.append((vx, vy, omega, duration))
        if vx > 0.0:
            self.forward_calls += 1
            if self.forward_calls == self.fail_forward_at:
                return 9001
            return 0
        if self.stop_codes:
            return self.stop_codes.pop(0)
        return 0


class BoundedWalkSmokeTests(unittest.TestCase):
    def test_dry_run_has_no_interface_check_or_sdk_import(self):
        output = io.StringIO()
        with mock.patch.object(walk, "validate_interface") as interface_check, mock.patch.object(
            walk, "load_sdk"
        ) as sdk_load, contextlib.redirect_stdout(output):
            result = walk.main(["--interface", "not-real", "--sdk-root", "/not/a/sdk"])
        self.assertEqual(result, 0)
        interface_check.assert_not_called()
        sdk_load.assert_not_called()
        self.assertIn("[DRY RUN]", output.getvalue())

    def test_execute_requires_both_physical_attestations_and_exact_confirmation(self):
        exact = ["--execute", "--confirmation", walk.CONFIRMATION]
        with mock.patch.object(walk, "load_sdk") as sdk_load:
            self.assertEqual(walk.main(exact), 2)
            self.assertEqual(walk.main(exact + ["--feet-loaded"]), 2)
            self.assertEqual(
                walk.main(exact + ["--feet-loaded", "--harness", "--confirmation", "wrong"]),
                2,
            )
        sdk_load.assert_not_called()

    def test_motion_limits_reject_nonpositive_nonfinite_and_over_cap(self):
        invalid = (
            (0.0, 0.4),
            (-0.01, 0.4),
            (0.050001, 0.4),
            (math.nan, 0.4),
            (0.05, 0.0),
            (0.05, 0.500001),
            (0.05, math.inf),
        )
        for forward, duration in invalid:
            with self.subTest(forward=forward, duration=duration):
                with self.assertRaises(ValueError):
                    walk.validate_motion(forward, duration)

    def test_mapping_step_has_separate_caps_and_confirmation(self):
        self.assertEqual(
            walk.validate_motion(
                0.10,
                1.0,
                max_forward_mps=walk.MAPPING_MAX_FORWARD_MPS,
                max_duration_s=walk.MAPPING_MAX_MOTION_SECONDS,
            ),
            (0.10, 1.0),
        )
        with self.assertRaises(ValueError):
            walk.validate_motion(
                0.1001,
                1.0,
                max_forward_mps=walk.MAPPING_MAX_FORWARD_MPS,
                max_duration_s=walk.MAPPING_MAX_MOTION_SECONDS,
            )
        output = io.StringIO()
        with mock.patch.object(walk, "load_sdk") as sdk_load, contextlib.redirect_stdout(output):
            result = walk.main(
                [
                    "--mapping-step",
                    "--forward",
                    "0.10",
                    "--duration",
                    "1.0",
                    "--execute",
                    "--feet-loaded",
                    "--harness",
                    "--confirmation",
                    walk.CONFIRMATION,
                ]
            )
        self.assertEqual(result, 2)
        sdk_load.assert_not_called()
        self.assertIn(walk.MAPPING_CONFIRMATION, output.getvalue())

    def test_walking_step_has_separate_caps_and_confirmation(self):
        self.assertEqual(
            walk.validate_motion(
                0.20,
                1.0,
                max_forward_mps=walk.WALKING_MAX_FORWARD_MPS,
                max_duration_s=walk.WALKING_MAX_MOTION_SECONDS,
            ),
            (0.20, 1.0),
        )
        output = io.StringIO()
        with mock.patch.object(walk, "load_sdk") as sdk_load, contextlib.redirect_stdout(output):
            result = walk.main(
                [
                    "--walking-step",
                    "--mapping-step",
                    "--execute",
                    "--feet-loaded",
                    "--harness",
                    "--confirmation",
                    walk.WALKING_CONFIRMATION,
                ]
            )
        self.assertEqual(result, 2)
        sdk_load.assert_not_called()
        self.assertIn("choose only one", output.getvalue())

    def test_requires_exact_static_fsm_501(self):
        self.assertEqual(walk.require_stationary_fsm(FakeClient()), (501, 0))
        with self.assertRaisesRegex(RuntimeError, "required FSM 501"):
            walk.require_stationary_fsm(FakeClient(fsm=802))
        with self.assertRaisesRegex(RuntimeError, "static fsm_mode 0"):
            walk.require_stationary_fsm(FakeClient(mode=1))

    def test_bounded_forward_is_straight_20hz_watchdog_and_zero_bursts(self):
        client = FakeClient()
        clock = FakeClock()
        count = walk.execute_bounded_forward(
            client,
            0.05,
            0.40,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(count, 8)
        self.assertEqual(len(client.calls), walk.STOP_REPETITIONS * 2 + count)
        self.assertTrue(
            all(call[:3] == (0.0, 0.0, 0.0) for call in client.calls[: walk.STOP_REPETITIONS])
        )
        self.assertTrue(
            all(call[:3] == (0.0, 0.0, 0.0) for call in client.calls[-walk.STOP_REPETITIONS :])
        )
        forward_calls = client.calls[walk.STOP_REPETITIONS : -walk.STOP_REPETITIONS]
        self.assertTrue(all(call[:3] == (0.05, 0.0, 0.0) for call in forward_calls))
        self.assertTrue(all(call[3] == walk.WATCHDOG_SECONDS for call in client.calls))

    def test_forward_rpc_failure_still_runs_entire_final_zero_burst(self):
        client = FakeClient(fail_forward_at=2)
        clock = FakeClock()
        with self.assertRaisesRegex(RuntimeError, "9001"):
            walk.execute_bounded_forward(
                client,
                0.05,
                0.40,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(client.forward_calls, 2)
        self.assertTrue(
            all(call[:3] == (0.0, 0.0, 0.0) for call in client.calls[-walk.STOP_REPETITIONS :])
        )

    def test_zero_burst_attempts_every_stop_and_checks_codes(self):
        client = FakeClient(stop_codes=[3102, 0, 0, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "3102"):
            walk.send_zero_burst(client, sleep=lambda _seconds: None)
        self.assertEqual(len(client.calls), walk.STOP_REPETITIONS)

    def test_fsm_mode_private_rpc_fallback_is_read_only(self):
        class OldSdkClient:
            def _Call(self, api_id, payload):
                self.observed = (api_id, payload)
                return 0, json_payload

        json_payload = '{"data": 0}'
        client = OldSdkClient()
        self.assertEqual(walk.get_fsm_mode(client), (0, 0))
        self.assertEqual(client.observed, (walk.GET_FSM_MODE_API_ID, "{}"))

    def test_source_contains_no_fsm_write_method(self):
        source = Path(walk.__file__).read_text(encoding="utf-8")
        forbidden_name = "Set" + "FsmId"
        self.assertNotIn(forbidden_name, source)


if __name__ == "__main__":
    unittest.main()
