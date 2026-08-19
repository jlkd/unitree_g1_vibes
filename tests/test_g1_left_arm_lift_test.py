import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import g1_left_arm_lift_test as control


class Motor:
    def __init__(self):
        self.mode = -1
        self.q = self.dq = self.tau = self.kp = self.kd = 123.0


class Message:
    def __init__(self):
        self.mode_machine = -1
        self.motor_cmd = [Motor() for _ in range(35)]


class LeftArmLiftTests(unittest.TestCase):
    def test_target_changes_exactly_three_left_arm_joints(self):
        initial = (0.0,) * 17
        delta = control.make_delta_map(-5.0, 10.0, 8.0)
        target = control.build_lift_target(initial, delta)
        changed = [
            joint
            for local, joint in enumerate(control.UPPER_BODY_JOINTS)
            if target[local] != initial[local]
        ]
        self.assertEqual(changed, list(control.SELECTED_JOINTS))
        self.assertAlmostEqual(target[15 - 12], math.radians(-5.0))
        self.assertAlmostEqual(target[16 - 12], math.radians(10.0))
        self.assertAlmostEqual(target[18 - 12], math.radians(8.0))

    def test_delta_and_joint_limits_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "within"):
            control.make_delta_map(16.0, 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "non-zero"):
            control.make_delta_map(0.0, 0.0, 0.0)
        initial = [0.0] * 17
        initial[16 - 12] = 2.20
        with self.assertRaisesRegex(ValueError, "left_shoulder_roll"):
            control.build_lift_target(initial, control.make_delta_map(0.0, 5.0, 0.0))

    def test_smooth_path_is_bounded_and_has_exact_endpoints(self):
        initial = (0.0,) * 17
        target = control.build_lift_target(
            initial, control.make_delta_map(-5.0, 10.0, 8.0)
        )
        duration = control.automatic_duration(initial, target)
        path = control.smooth_path(initial, target, duration)
        self.assertEqual(path[0], initial)
        self.assertEqual(path[-1], target)
        peak = max(
            abs(a - b)
            for previous, current in zip(path, path[1:])
            for a, b in zip(previous, current)
        )
        self.assertLessEqual(peak, control.MAX_COMMAND_STEP_RAD)

    def test_message_writes_official_upper_layout_and_not_legs(self):
        message = Message()
        leg_before = [vars(motor).copy() for motor in message.motor_cmd[:12]]
        trailing_before = [vars(motor).copy() for motor in message.motor_cmd[30:]]
        target = tuple(index / 100.0 for index in range(17))
        control.configure_message(message, target, 0.4)
        self.assertEqual(message.mode_machine, -1)
        self.assertEqual([vars(motor) for motor in message.motor_cmd[:12]], leg_before)
        self.assertEqual([vars(motor) for motor in message.motor_cmd[30:]], trailing_before)
        self.assertEqual(
            tuple(message.motor_cmd[joint].q for joint in control.UPPER_BODY_JOINTS),
            target,
        )
        self.assertTrue(
            all(message.motor_cmd[joint].mode == -1 for joint in control.UPPER_BODY_JOINTS)
        )
        self.assertTrue(
            all(message.motor_cmd[joint].kp == 60.0 for joint in control.UPPER_BODY_JOINTS)
        )
        self.assertTrue(
            all(message.motor_cmd[joint].kd == 1.5 for joint in control.UPPER_BODY_JOINTS)
        )
        self.assertAlmostEqual(message.motor_cmd[control.WEIGHT_SLOT].q, 0.4)

    def test_dry_run_needs_neither_interface_nor_sdk_import(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = control.main(
                [
                    "--interface",
                    "not-real",
                    "--sdk-root",
                    "/not/a/sdk",
                ]
            )
        self.assertEqual(result, 0)
        self.assertIn("[DRY RUN]", output.getvalue())

    def test_sdk_root_and_origin_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "unitree_sdk2py"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            self.assertEqual(control.resolve_sdk_root(root), root.resolve())
            self.assertEqual(
                control.verify_sdk_origin(package / "__init__.py", root),
                (package / "__init__.py").resolve(),
            )
            with self.assertRaisesRegex(RuntimeError, "expected beneath"):
                control.verify_sdk_origin(Path(directory).parent / "elsewhere.py", root)

    def test_factory_fsm_accepts_supported_variants_and_optional_exact_assertion(self):
        for fsm in sorted(control.COMPATIBLE_FACTORY_FSMS):
            client = SimpleNamespace(GetFsmId=lambda value=fsm: (0, value), GetFsmMode=lambda: (0, 0))
            self.assertEqual(control.verify_factory_fsm(client), (fsm, 0))
        client = SimpleNamespace(GetFsmId=lambda: (0, 500), GetFsmMode=lambda: (0, 0))
        with self.assertRaisesRegex(RuntimeError, "explicitly required"):
            control.verify_factory_fsm(client, 501)
        dynamic = SimpleNamespace(GetFsmId=lambda: (0, 501), GetFsmMode=lambda: (0, 1))
        with self.assertRaisesRegex(RuntimeError, "static factory"):
            control.verify_factory_fsm(dynamic)

    def test_private_fsm_mode_fallback_and_ai_ownership(self):
        client = SimpleNamespace(_Call=lambda _api, _payload: (0, json.dumps({"data": 0})))
        self.assertEqual(control.get_fsm_mode(client), (0, 0))
        control.check_ai_ownership(
            SimpleNamespace(CheckMode=lambda: (0, {"name": "ai"}))
        )
        with self.assertRaisesRegex(RuntimeError, "ai motion ownership"):
            control.check_ai_ownership(
                SimpleNamespace(CheckMode=lambda: (0, {"name": "normal"}))
            )

    def test_factory_service_switch_is_reissued_until_status_changes(self):
        class ServiceClient:
            def __init__(self):
                self.status = control.SERVICE_RUNNING
                self.calls = 0

            def ServiceSwitch(self, name, enabled):
                self.asserted = (name, enabled)
                self.calls += 1
                if self.calls == 3:
                    self.status = control.SERVICE_STOPPED
                return 0

            def ServiceList(self):
                return 0, [
                    SimpleNamespace(
                        name=control.ARM_ACTION_SERVICE,
                        status=self.status,
                    )
                ]

        client = ServiceClient()
        control.set_factory_arm_service(
            client, False, timeout=1.0, poll_interval=0.0
        )
        self.assertEqual(client.calls, 3)
        self.assertEqual(client.asserted, (control.ARM_ACTION_SERVICE, False))

    def test_factory_service_switch_uses_raw_returned_status(self):
        class RawServiceClient:
            def __init__(self):
                self.calls = 0

            def _Call(self, api_id, payload):
                self.calls += 1
                request = json.loads(payload)
                self.observed = (api_id, request)
                status = 0 if self.calls < 2 else control.SERVICE_STOPPED
                return 0, json.dumps({"status": status})

            def ServiceList(self):
                raise AssertionError("raw status must not rely on stale ServiceList")

        client = RawServiceClient()
        control.set_factory_arm_service(
            client, False, timeout=1.0, poll_interval=0.0
        )
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.observed[0], control.SERVICE_SWITCH_API_ID)
        self.assertEqual(
            client.observed[1],
            {"name": control.ARM_ACTION_SERVICE, "switch": 0},
        )


if __name__ == "__main__":
    unittest.main()
