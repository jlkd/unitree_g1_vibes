from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest

import numpy as np

import expert_recorder_core as recorder


def fake_lowstate() -> SimpleNamespace:
    motors = []
    for index in range(35):
        motors.append(
            SimpleNamespace(
                mode=1,
                q=0.01 * index,
                dq=-0.02 * index,
                ddq=0.03 * index,
                tau_est=-0.04 * index,
                temperature=[30 + index, 31 + index],
                vol=47.0 + 0.01 * index,
                sensor=[index, index + 100],
                motorstate=index,
                reserve=[index, 0, 0, 0],
            )
        )
    return SimpleNamespace(
        version=[2, 1],
        mode_pr=3,
        mode_machine=5,
        tick=123456,
        imu_state=SimpleNamespace(
            quaternion=[1.0, 0.1, 0.2, 0.3],
            gyroscope=[0.4, 0.5, 0.6],
            accelerometer=[1.1, 2.2, 9.3],
            rpy=[0.01, -0.02, 0.03],
            temperature=42,
        ),
        motor_state=motors,
        wireless_remote=list(range(40)),
        reserve=[9, 8, 7, 6],
        crc=0xDEADBEEF,
    )


class LowStateConversionTests(unittest.TestCase):
    def test_exact_joint_mapping_and_action_mask(self) -> None:
        self.assertEqual(len(recorder.JOINT_NAMES_29), 29)
        self.assertEqual(recorder.JOINT_NAMES_29[0], "left_hip_pitch")
        self.assertEqual(recorder.JOINT_NAMES_29[12], "waist_yaw")
        self.assertEqual(recorder.JOINT_NAMES_29[15], "left_shoulder_pitch")
        self.assertEqual(recorder.JOINT_NAMES_29[28], "right_wrist_yaw")
        self.assertEqual(recorder.ARM_ACTION_MASK_29, (0,) * 15 + (1,) * 14)

    def test_message_is_deep_copied_with_all_raw_slots(self) -> None:
        message = fake_lowstate()
        sample = recorder.lowstate_message_to_sample(
            message, host_monotonic_ns=11, host_unix_ns=22
        )
        self.assertEqual(sample["host_monotonic_ns"], 11)
        self.assertEqual(sample["lowstate"]["version"], [2, 1])
        self.assertEqual(len(sample["lowstate"]["motor_state"]), 35)
        motor = sample["lowstate"]["motor_state"][18]
        self.assertAlmostEqual(motor["q"], 0.18)
        self.assertAlmostEqual(motor["dq"], -0.36)
        self.assertAlmostEqual(motor["ddq"], 0.54)
        self.assertAlmostEqual(motor["tau_est"], -0.72)
        self.assertEqual(motor["temperature"], [48, 49])
        self.assertEqual(motor["sensor"], [18, 118])
        self.assertEqual(sample["lowstate"]["imu"]["quaternion_wxyz"], [1.0, 0.1, 0.2, 0.3])

        message.motor_state[18].q = 999.0
        message.motor_state[18].temperature[0] = 999
        message.imu_state.quaternion[0] = 0.0
        self.assertAlmostEqual(motor["q"], 0.18)
        self.assertEqual(motor["temperature"], [48, 49])
        self.assertEqual(sample["lowstate"]["imu"]["quaternion_wxyz"][0], 1.0)

    def test_rejects_short_or_nonfinite_state(self) -> None:
        short = fake_lowstate()
        short.motor_state = short.motor_state[:28]
        with self.assertRaises(ValueError):
            recorder.lowstate_message_to_sample(short)
        invalid = fake_lowstate()
        invalid.motor_state[3].q = math.nan
        with self.assertRaises(ValueError):
            recorder.lowstate_message_to_sample(invalid)

    def test_monitor_allows_uint32_wrap_but_flags_reset(self) -> None:
        monitor = recorder.LowStateMonitor()
        now = time.monotonic_ns()
        wall = time.time_ns()
        for sequence, tick in enumerate((0xFFFFFFFE, 0xFFFFFFFF, 0, 1)):
            sample = recorder.make_synthetic_sample(
                sequence, start_monotonic_ns=now, start_unix_ns=wall
            )
            sample["lowstate"]["tick"] = tick
            monitor.ingest_sample(sample)
        self.assertEqual(monitor.status(warmup_seconds=0)["tick_regressions"], 0)
        reset = recorder.make_synthetic_sample(
            5, start_monotonic_ns=now, start_unix_ns=wall
        )
        reset["lowstate"]["tick"] = 0
        monitor.ingest_sample(reset)
        self.assertEqual(monitor.status(warmup_seconds=0)["tick_regressions"], 1)

    def test_high_rate_callbacks_are_sampled_at_fifty_hz(self) -> None:
        monitor = recorder.LowStateMonitor(sample_rate_hz=50.0)
        emitted: list[dict] = []
        monitor.set_sample_sink(emitted.append)
        end_monotonic = time.monotonic_ns()
        end_unix = time.time_ns()
        start_monotonic = end_monotonic - int(2.2e9)
        start_unix = end_unix - int(2.2e9)
        for sequence in range(2201):
            monitor.ingest_sample(
                recorder.make_synthetic_sample(
                    sequence,
                    rate_hz=1000.0,
                    start_monotonic_ns=start_monotonic,
                    start_unix_ns=start_unix,
                )
            )
        status = monitor.status(warmup_seconds=2.0)
        self.assertTrue(status["healthy"], status["reasons"])
        self.assertEqual(status["received"], 2201)
        self.assertGreaterEqual(status["emitted"], 109)
        self.assertLessEqual(status["emitted"], 112)
        self.assertAlmostEqual(status["rate_hz"], 50.0, delta=0.2)
        self.assertEqual(len(emitted), status["emitted"])


class EpisodeTests(unittest.TestCase):
    def _prime_monitor(self, monitor: recorder.LowStateMonitor, count: int = 30) -> tuple[int, int]:
        end_monotonic = time.monotonic_ns()
        end_unix = time.time_ns()
        start_monotonic = end_monotonic - int((count - 1) * 0.02 * 1e9)
        start_unix = end_unix - int((count - 1) * 0.02 * 1e9)
        for sequence in range(count):
            monitor.ingest_sample(
                recorder.make_synthetic_sample(
                    sequence,
                    start_monotonic_ns=start_monotonic,
                    start_unix_ns=start_unix,
                )
            )
        return end_monotonic, end_unix

    def test_start_stop_atomically_builds_training_episode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            monitor = recorder.LowStateMonitor()
            end_monotonic, end_unix = self._prime_monitor(monitor)
            store = recorder.EpisodeStore(Path(directory), "reach hold lift", "eno2")
            controller = recorder.RecorderController(
                monitor, store, pre_roll_s=0.25, post_roll_s=0.0, warmup_s=0.2
            )
            partial = controller.start(
                {
                    "collection_control_regime": "normal_mode_static_test",
                    "deployment_control_regime": "balanced_stand_plus_arm_sdk",
                    "mechanical_support": "none",
                    "cup_state": "empty",
                    "cup_mass_kg": 0.1547,
                }
            )
            self.assertTrue(partial.name.endswith(".partial"))
            for sequence in range(30, 45):
                monitor.ingest_sample(
                    recorder.make_synthetic_sample(
                        sequence,
                        start_monotonic_ns=end_monotonic - int(29 * 0.02 * 1e9),
                        start_unix_ns=end_unix - int(29 * 0.02 * 1e9),
                    )
                )
            self.assertTrue(controller.mark("contact"))
            controller.request_stop({"outcome": "success", "interrupted": False}, post_roll_s=0)
            self.assertTrue(controller.wait_until_idle())
            state = controller.state()
            self.assertIsNone(state["last_error"])
            result = state["last_result"]
            self.assertTrue(result.path.is_dir())
            self.assertFalse(partial.exists())
            self.assertTrue((result.path / "manifest.json").is_file())

            metadata = json.loads((result.path / "metadata.json").read_text())
            self.assertEqual(metadata["topics_read"], ["rt/lowstate"])
            self.assertEqual(metadata["topics_written"], [])
            self.assertEqual(metadata["action_mask29"], [0] * 15 + [1] * 14)
            self.assertEqual(metadata["training_export"]["action_source"], "derived_future_state")
            self.assertGreaterEqual(metadata["validation"]["sample_count"], 15)

            with np.load(result.path / "trajectory.npz", allow_pickle=False) as trajectory:
                rows = metadata["validation"]["sample_count"]
                self.assertEqual(trajectory["q29"].shape, (rows, 29))
                self.assertEqual(trajectory["q35"].shape, (rows, 35))
                self.assertEqual(trajectory["temperature35x2"].shape, (rows, 35, 2))
                np.testing.assert_array_equal(trajectory["action_mask29"], [0] * 15 + [1] * 14)
                self.assertTrue(np.isnan(trajectory["target_q29"][-1]).all())

    def test_zero_torque_label_requires_support(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            monitor = recorder.LowStateMonitor()
            self._prime_monitor(monitor)
            controller = recorder.RecorderController(
                monitor,
                recorder.EpisodeStore(Path(directory), "test", "eno2"),
                warmup_s=0.2,
            )
            with self.assertRaisesRegex(ValueError, "requires harness or rigid support"):
                controller.start(
                    {
                        "collection_control_regime": "whole_body_zero_torque_supported",
                        "mechanical_support": "none",
                    }
                )

    def test_legacy_flat_row_can_be_replayed(self) -> None:
        row = {
            "wall_time_unix": 10.0,
            "low.tick": 123,
            "low.mode_pr": 0,
            "low.mode_machine": 5,
            "low.imu.quaternion.w": 1.0,
        }
        for index, name in enumerate(recorder.JOINT_NAMES_29):
            row[f"joint.{name}.q"] = index * 0.01
            row[f"joint.{name}.dq"] = index * 0.02
            row[f"joint.{name}.tau_est"] = index * 0.03
        sample = recorder.legacy_flat_row_to_sample(
            row, host_monotonic_ns=1_000, host_unix_ns=2_000
        )
        self.assertEqual(sample["lowstate"]["tick"], 123)
        self.assertAlmostEqual(sample["lowstate"]["motor_state"][28]["q"], 0.28)
        self.assertEqual(sample["source_replay"]["format"], "legacy_flat_jsonl")


if __name__ == "__main__":
    unittest.main()
