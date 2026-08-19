import ast
import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

import g1_enter_motion_501 as transition


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, float(seconds))


class FakeClient:
    def __init__(self, *, fsm=1, mode=0, set_codes=None, transition_delay_reads=1):
        self.fsm = fsm
        self.mode = mode
        self.set_codes = list(set_codes or [0, 0])
        self.transition_delay_reads = transition_delay_reads
        self.pending = None
        self.remaining = 0
        self.targets = []
        self.zero_commands = []
        self.timeout = None
        self.initialized = False

    def SetTimeout(self, value):
        self.timeout = value

    def Init(self):
        self.initialized = True

    def GetFsmId(self):
        if self.pending is not None:
            if self.remaining <= 0:
                self.fsm = self.pending
                self.pending = None
            else:
                self.remaining -= 1
        return 0, self.fsm

    def GetFsmMode(self):
        return 0, self.mode

    def SetFsmId(self, target):
        self.targets.append(target)
        code = self.set_codes.pop(0) if self.set_codes else 0
        if code == 0:
            self.pending = target
            self.remaining = self.transition_delay_reads
        return code

    def SetVelocity(self, vx, vy, omega, duration):
        self.zero_commands.append((vx, vy, omega, duration))
        return 0


class Motion501TransitionTests(unittest.TestCase):
    def test_fsm_mode_private_rpc_fallback_is_read_only(self):
        class OldSdkClient:
            def _Call(self, api_id, payload):
                self.observed = (api_id, payload)
                return 0, '{"data": 0}'

        client = OldSdkClient()
        self.assertEqual(transition.get_fsm_mode(client), (0, 0))
        self.assertEqual(
            client.observed,
            (transition.GET_FSM_MODE_API_ID, "{}"),
        )

    def test_success_sends_only_one_four_then_one_501(self):
        clock = FakeClock()
        client = FakeClient()
        result = transition.execute_sequence(
            client,
            timeout_s=5.0,
            settle_s=0.2,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result, (501, 0))
        self.assertEqual(client.targets, [4, 501])
        self.assertEqual(client.zero_commands, [])

    def test_refuses_wrong_initial_fsm_without_write(self):
        client = FakeClient(fsm=4)
        with self.assertRaisesRegex(RuntimeError, "expected FSM 1/fsm_mode 0"):
            transition.execute_sequence(client, timeout_s=5.0, settle_s=0.2)
        self.assertEqual(client.targets, [])

    def test_refuses_nonstatic_initial_mode_without_write(self):
        client = FakeClient(mode=1)
        with self.assertRaisesRegex(RuntimeError, "fsm_mode 0"):
            transition.execute_sequence(client, timeout_s=5.0, settle_s=0.2)
        self.assertEqual(client.targets, [])

    def test_nonzero_set_code_is_inspected_and_not_retried(self):
        client = FakeClient(set_codes=[3102])
        with self.assertRaisesRegex(RuntimeError, "3102"):
            transition.execute_sequence(client, timeout_s=5.0, settle_s=0.2)
        self.assertEqual(client.targets, [4])

    def test_unexpected_intermediate_fsm_aborts(self):
        class UnexpectedClient(FakeClient):
            def SetFsmId(self, target):
                self.targets.append(target)
                self.fsm = 500
                return 0

        client = UnexpectedClient()
        with self.assertRaisesRegex(RuntimeError, "unexpected FSM 500"):
            transition.execute_sequence(client, timeout_s=5.0, settle_s=0.2)
        self.assertEqual(client.targets, [4])

    def test_transient_dynamic_mode_is_allowed_but_not_accepted_as_final(self):
        class DynamicThenStaticClient(FakeClient):
            def __init__(self):
                super().__init__(transition_delay_reads=0)
                self.dynamic_reads = 0

            def SetFsmId(self, target):
                result = super().SetFsmId(target)
                self.dynamic_reads = 1
                return result

            def GetFsmMode(self):
                if self.dynamic_reads:
                    self.dynamic_reads -= 1
                    return 0, 1
                return 0, 0

        client = DynamicThenStaticClient()
        clock = FakeClock()
        result = transition.execute_sequence(
            client,
            timeout_s=5.0,
            settle_s=0.2,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result, (501, 0))
        self.assertEqual(client.targets, [4, 501])

    def test_feet_unloaded_mode_during_poll_aborts(self):
        class UnloadedClient(FakeClient):
            def SetFsmId(self, target):
                result = super().SetFsmId(target)
                self.mode = 2
                return result

        client = UnloadedClient()
        with self.assertRaisesRegex(RuntimeError, "feet-unloaded fsm_mode 2"):
            transition.execute_sequence(client, timeout_s=5.0, settle_s=0.2)
        self.assertEqual(client.targets, [4])

    def test_resume_ready_sends_only_target_501(self):
        client = FakeClient(fsm=4, transition_delay_reads=0)
        clock = FakeClock()
        result = transition.execute_from_ready(
            client,
            timeout_s=5.0,
            settle_s=0.2,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual(result, (501, 0))
        self.assertEqual(client.targets, [501])

    def test_timeout_does_not_repeat_state_request(self):
        clock = FakeClock()
        client = FakeClient(transition_delay_reads=10_000)
        with self.assertRaisesRegex(RuntimeError, "did not settle"):
            transition.execute_sequence(
                client,
                timeout_s=0.3,
                settle_s=0.2,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(client.targets, [4])

    def test_cleanup_sends_three_zero_only_commands(self):
        client = FakeClient()
        errors = transition.send_repeated_zero_velocity(
            client, sleep=lambda _seconds: None
        )
        self.assertEqual(errors, [])
        self.assertEqual(
            client.zero_commands,
            [(0.0, 0.0, 0.0, 0.25)] * 3,
        )

    def test_cleanup_inspects_nonzero_codes_and_continues(self):
        class CleanupClient:
            def __init__(self):
                self.calls = 0

            def SetVelocity(self, *_args):
                self.calls += 1
                return 3102 if self.calls == 1 else 0

        client = CleanupClient()
        errors = transition.send_repeated_zero_velocity(
            client, sleep=lambda _seconds: None
        )
        self.assertEqual(client.calls, 3)
        self.assertEqual(len(errors), 1)
        self.assertIn("3102", errors[0])

    def test_dry_run_never_loads_sdk(self):
        output = io.StringIO()
        with mock.patch.object(
            transition, "load_sdk", side_effect=AssertionError("SDK imported")
        ), contextlib.redirect_stdout(output):
            result = transition.main([])
        self.assertEqual(result, 0)
        self.assertIn("[DRY RUN]", output.getvalue())

    def test_execute_requires_both_physical_flags_and_exact_token(self):
        for argv in (
            ["--execute"],
            ["--execute", "--feet-loaded"],
            ["--execute", "--feet-loaded", "--harness"],
            [
                "--execute",
                "--feet-loaded",
                "--harness",
                "--confirmation",
                "wrong",
            ],
        ):
            with self.subTest(argv=argv), mock.patch.object(
                transition, "load_sdk", side_effect=AssertionError("SDK imported")
            ):
                self.assertEqual(transition.main(argv), 2)

    def test_fake_execute_runs_sequence_and_final_zero_cleanup(self):
        clock = FakeClock()
        client = FakeClient(transition_delay_reads=0)
        sdk = {
            "origin": Path("/fake/unitree_sdk2py/__init__.py"),
            "ChannelFactoryInitialize": mock.Mock(),
            "LocoClient": lambda: client,
        }
        argv = [
            "--execute",
            "--feet-loaded",
            "--harness",
            "--confirmation",
            transition.CONFIRMATION,
            "--timeout",
            "5",
            "--settle",
            "0.2",
        ]
        output = io.StringIO()
        with mock.patch.object(transition, "validate_interface"), mock.patch.object(
            transition, "resolve_sdk_root", return_value=Path("/fake")
        ), mock.patch.object(transition, "load_sdk", return_value=sdk), mock.patch.object(
            transition.time, "monotonic", clock.monotonic
        ), mock.patch.object(transition.time, "sleep", clock.sleep), contextlib.redirect_stdout(
            output
        ):
            result = transition.main(argv)
        self.assertEqual(result, 0)
        self.assertEqual(client.targets, [4, 501])
        self.assertEqual(client.zero_commands, [(0.0, 0.0, 0.0, 0.25)] * 3)
        self.assertIn("[VERIFIED] reported FSM 501, fsm_mode 0", output.getvalue())

    def test_source_contains_no_start_move_or_nonzero_velocity_call(self):
        source_path = Path(transition.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        attributes = {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        self.assertNotIn("Start", attributes)
        self.assertNotIn("Move", attributes)
        velocity_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "SetVelocity"
        ]
        self.assertEqual(len(velocity_calls), 1)
        call = velocity_calls[0]
        self.assertEqual(
            [ast.literal_eval(argument) for argument in call.args[:3]],
            [0.0, 0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
