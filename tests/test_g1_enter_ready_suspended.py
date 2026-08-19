import contextlib
import io
import unittest

import g1_enter_ready_suspended as transition


class FakeClient:
    def __init__(self, sequence, set_code=0, mode=(0, 0)):
        self.sequence = list(sequence)
        self.set_code = set_code
        self.mode = mode
        self.targets = []

    def GetFsmId(self):
        if len(self.sequence) > 1:
            return self.sequence.pop(0)
        return self.sequence[0]

    def GetFsmMode(self):
        return self.mode

    def SetFsmId(self, target):
        self.targets.append(target)
        return self.set_code


class ReadyTransitionTests(unittest.TestCase):
    def test_sends_exactly_one_target_four_and_verifies(self):
        client = FakeClient([(0, 0), (0, 0), (0, 4)])
        clock = iter((0.0, 0.0, 0.1, 0.2, 0.3))
        result = transition.execute_transition_step(
            client,
            source_fsm=0,
            target_fsm=4,
            timeout_s=5.0,
            monotonic=lambda: next(clock),
            sleep=lambda _seconds: None,
        )
        self.assertEqual(result, (4, 0))
        self.assertEqual(client.targets, [4])

    def test_refuses_unexpected_source_without_write(self):
        client = FakeClient([(0, 1)])
        with self.assertRaisesRegex(RuntimeError, "expected FSM 0"):
            transition.execute_transition_step(
                client, source_fsm=0, target_fsm=4, timeout_s=5.0
            )
        self.assertEqual(client.targets, [])

    def test_failed_set_is_not_retried(self):
        client = FakeClient([(0, 0)], set_code=3102)
        with self.assertRaisesRegex(RuntimeError, "3102"):
            transition.execute_transition_step(
                client, source_fsm=0, target_fsm=4, timeout_s=5.0
            )
        self.assertEqual(client.targets, [4])

    def test_ready_sequence_verifies_damping_before_ready(self):
        client = FakeClient(
            [(0, 0), (0, 1), (0, 1), (0, 4)],
            mode=(0, 0),
        )
        result = transition.execute_ready_sequence(
            client,
            timeout_s=5.0,
            settle_s=0.0,
        )
        self.assertEqual(result, (4, 0))
        self.assertEqual(client.targets, [1, 4])

    def test_dry_run_imports_no_sdk_and_writes_nothing(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = transition.main([])
        self.assertEqual(result, 0)
        self.assertIn("[DRY RUN]", output.getvalue())


if __name__ == "__main__":
    unittest.main()
