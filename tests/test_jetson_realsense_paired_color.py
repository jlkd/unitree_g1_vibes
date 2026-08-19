from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import struct
import unittest
from unittest import mock
import zlib

import numpy as np

import jetson_realsense_suite as suite


ROOT = Path(__file__).resolve().parents[1]
SENDER = ROOT / "jetson_realsense_suite.py"
TIMESTAMP_DOMAIN = "timestamp_domain.hardware_clock"
DEVICE_IDENTITY = (
    "Intel RealSense D435I",
    suite.DEFAULT_SERIAL,
    "5.15.1.55",
)


def calibration(width: int, height: int) -> dict:
    return {
        "depth_scale_m": 0.001,
        "depth_intrinsics": {
            "width": width,
            "height": height,
            "fx": 1.0,
            "fy": 1.0,
            "ppx": 0.5,
            "ppy": 0.5,
            "model": "none",
            "coeffs": [0.0] * 5,
        },
        "color_intrinsics": {
            "width": width,
            "height": height,
            "fx": 2.0,
            "fy": 2.0,
            "ppx": 0.5,
            "ppy": 0.5,
            "model": "none",
            "coeffs": [0.0] * 5,
        },
        "depth_to_color": {
            "rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "translation_m": [0.0, 0.0, 0.0],
        },
    }


class PairedColorArgumentTests(unittest.TestCase):
    def test_defaults_retain_g1d1_and_existing_preview(self) -> None:
        args = suite.build_parser().parse_args([])
        suite._validate_arguments(args)

        self.assertFalse(args.paired_color)
        self.assertFalse(args.no_depth_preview)
        self.assertEqual(args.paired_color_ack, "")
        self.assertEqual(args.paired_color_max_skew_ms, 20.0)
        self.assertEqual(
            args.video_startup_timeout_s, suite.DEFAULT_VIDEO_STARTUP_TIMEOUT_S
        )
        self.assertEqual(
            args.video_stall_timeout_s, suite.DEFAULT_VIDEO_STALL_TIMEOUT_S
        )
        self.assertEqual(suite._paired_color_profile(args), (640, 480, 30))
        self.assertEqual(suite.METRIC_DEPTH_MAGIC, b"G1D1")
        self.assertEqual(suite.METRIC_DEPTH_PREFIX.format, "!4sII")

    def test_paired_color_requires_the_exact_acknowledgement(self) -> None:
        parser = suite.build_parser()
        for token in ("", suite.PAIRED_COLOR_ACK_TOKEN + " ", "yes"):
            args = parser.parse_args(
                ["--paired-color", "--paired-color-ack", token]
            )
            with self.assertRaisesRegex(SystemExit, "paired-color refused"):
                suite._validate_arguments(args)

        args = parser.parse_args(
            [
                "--paired-color",
                "--paired-color-ack",
                suite.PAIRED_COLOR_ACK_TOKEN,
            ]
        )
        suite._validate_arguments(args)

    def test_paired_profile_defaults_and_overrides_are_explicit(self) -> None:
        args = suite.build_parser().parse_args(
            [
                "--paired-color",
                "--paired-color-ack",
                suite.PAIRED_COLOR_ACK_TOKEN,
                "--width",
                "848",
                "--height",
                "480",
                "--fps",
                "30",
            ]
        )
        self.assertEqual(suite._paired_color_profile(args), (848, 480, 30))

        args.paired_color_width = 640
        args.paired_color_height = 360
        args.paired_color_fps = 15
        suite._validate_arguments(args)
        self.assertEqual(suite._paired_color_profile(args), (640, 360, 15))
        self.assertEqual(
            suite._paired_transmitted_color_shape(args), (480, 848, 3)
        )

    def test_skew_bound_must_be_finite_and_is_enforced_at_boundary(self) -> None:
        parser = suite.build_parser()
        for value in ("nan", "inf", "-0.1"):
            args = parser.parse_args(["--max-pair-skew-ms", value])
            with self.assertRaisesRegex(SystemExit, "finite and non-negative"):
                suite._validate_arguments(args)

        self.assertEqual(suite._validated_pair_skew_ms(100.0, 120.0, 20.0), 20.0)
        with self.assertRaisesRegex(RuntimeError, "exceeds skew bound"):
            suite._validated_pair_skew_ms(100.0, 120.001, 20.0)
        with self.assertRaisesRegex(RuntimeError, "must be finite"):
            suite._validated_pair_skew_ms(float("nan"), 100.0, 20.0)

    def test_pair_timestamp_domains_must_be_explicit_and_equal(self) -> None:
        self.assertEqual(
            suite._validated_timestamp_domains(TIMESTAMP_DOMAIN, TIMESTAMP_DOMAIN),
            TIMESTAMP_DOMAIN,
        )
        with self.assertRaisesRegex(RuntimeError, "must be non-empty"):
            suite._validated_timestamp_domains("", TIMESTAMP_DOMAIN)
        with self.assertRaisesRegex(RuntimeError, "domains differ"):
            suite._validated_timestamp_domains(
                TIMESTAMP_DOMAIN,
                "timestamp_domain.system_time",
            )

    def test_invalid_pairs_are_dropped_until_bounded_fatal_streak(self) -> None:
        state = suite.CaptureState()
        for count in range(1, 3):
            suite._record_paired_frame_failure(
                state,
                RuntimeError("temporary skew"),
                max_consecutive_failures=3,
            )
            self.assertEqual(state.paired_frames_dropped, count)
            self.assertEqual(state.consecutive_pair_failures, count)
            self.assertIsNone(state.callback_error)
        suite._record_paired_frame_failure(
            state,
            RuntimeError("persistent skew"),
            max_consecutive_failures=3,
        )
        self.assertIn("3 consecutive frames", state.callback_error)

    def test_no_depth_preview_builds_no_depth_encoder(self) -> None:
        args = suite.build_parser().parse_args(
            ["--no-depth-preview", "--rgbd-only"]
        )
        suite._validate_arguments(args)
        self.assertFalse(args.no_metric_depth_tcp)
        with mock.patch.object(suite, "VideoSender") as sender_type:
            depth_sender, ir_sender, senders = suite._video_senders_for_args(
                args, object()
            )
        self.assertIsNone(depth_sender)
        self.assertIsNone(ir_sender)
        self.assertEqual(senders, [])
        sender_type.assert_not_called()

    def test_paired_color_cannot_disable_its_g1d2_transport(self) -> None:
        args = suite.build_parser().parse_args(
            [
                "--paired-color",
                "--paired-color-ack",
                suite.PAIRED_COLOR_ACK_TOKEN,
                "--no-metric-depth-tcp",
            ]
        )
        with self.assertRaisesRegex(SystemExit, "requires metric TCP"):
            suite._validate_arguments(args)

    def test_video_progress_timeouts_must_be_finite_and_positive(self) -> None:
        parser = suite.build_parser()
        for option in ("--video-startup-timeout-s", "--video-stall-timeout-s"):
            for value in ("0", "-1", "nan", "inf"):
                args = parser.parse_args([option, value])
                with self.assertRaisesRegex(SystemExit, "finite and positive"):
                    suite._validate_arguments(args)

    def test_librealsense_alignment_targets_native_depth_and_is_fail_closed(
        self,
    ) -> None:
        rs = mock.Mock()
        rs.stream.depth = object()
        expected_aligner = object()
        rs.align.return_value = expected_aligner
        self.assertIs(suite._build_paired_color_aligner(rs), expected_aligner)
        rs.align.assert_called_once_with(rs.stream.depth)

        native_depth = mock.Mock()
        native_depth.get_frame_number.return_value = 41
        source_color = mock.Mock()
        aligned_depth = mock.Mock()
        aligned_depth.get_frame_number.return_value = 41
        aligned_color = mock.Mock()
        frames = mock.Mock()
        frames.get_depth_frame.return_value = native_depth
        frames.get_color_frame.return_value = source_color
        aligned_frames = mock.Mock()
        aligned_frames.get_depth_frame.return_value = aligned_depth
        aligned_frames.get_color_frame.return_value = aligned_color
        aligner = mock.Mock()
        aligner.process.return_value = aligned_frames

        result = suite._aligned_color_frames(frames, aligner)
        self.assertEqual(result, (native_depth, source_color, aligned_color))
        aligner.process.assert_called_once_with(frames)

        aligner.process.side_effect = RuntimeError("alignment unavailable")
        with self.assertRaisesRegex(RuntimeError, "alignment failed"):
            suite._aligned_color_frames(frames, aligner)

        aligner.process.side_effect = None
        aligned_frames.get_color_frame.return_value = None
        with self.assertRaisesRegex(RuntimeError, "incomplete frameset"):
            suite._aligned_color_frames(frames, aligner)


class MetricRecordCompatibilityTests(unittest.TestCase):
    def test_g1d1_record_remains_byte_compatible(self) -> None:
        depth = np.array([[0, 1], [256, 65535]], dtype=np.uint16)
        server = suite.MetricDepthTcpServer(
            "127.0.0.1", 5604, 5.0, 1, calibration(2, 2)
        )
        record = server._record((7, depth, 11, 123.5, 999))

        self.assertEqual(len(record), 523)
        self.assertEqual(
            hashlib.sha256(record).hexdigest(),
            "1c53d8e96dffb6c1c4d24e296020b83bb3b5b4884081cdd7b611283ce7bdbaff",
        )

    def test_g1d2_layout_and_both_lossless_payloads_round_trip(self) -> None:
        depth = np.array([[0, 1, 1000], [256, 4096, 65535]], dtype=np.uint16)
        color = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
        active_calibration = calibration(3, 2)
        active_calibration["color_intrinsics"]["width"] = 640
        active_calibration["color_intrinsics"]["height"] = 480
        active_calibration["depth_to_color"]["translation_m"] = [0.01, 0.0, 0.0]
        server = suite.PairedDepthColorTcpServer(
            "127.0.0.1",
            5604,
            5.0,
            1,
            active_calibration,
            "capture-test-001",
            *DEVICE_IDENTITY,
        )
        record = server._record(
            (
                7,
                depth,
                11,
                123.5,
                TIMESTAMP_DOMAIN,
                color,
                17,
                125.0,
                TIMESTAMP_DOMAIN,
                1.5,
                999,
            )
        )

        # Parse from the wire specification itself, not the sender's parser or
        # protocol constants, so a shared implementation bug cannot mask a
        # layout regression.
        prefix = struct.Struct("!4sIII")
        magic, json_size, depth_size, color_size = prefix.unpack_from(record)
        self.assertEqual(magic, b"G1D2")
        offset = prefix.size
        header = json.loads(record[offset : offset + json_size].decode("utf-8"))
        offset += json_size
        depth_payload = record[offset : offset + depth_size]
        offset += depth_size
        color_payload = record[offset : offset + color_size]
        offset += color_size
        self.assertEqual(offset, len(record))

        self.assertEqual(header["protocol"], 2)
        self.assertEqual(header["shape"], [2, 3])
        self.assertEqual(header["dtype"], "uint16")
        self.assertEqual(header["sequence"], 7)
        self.assertEqual(header["frame_number"], 11)
        self.assertEqual(header["sensor_timestamp_ms"], 123.5)
        self.assertEqual(header["host_time_ns"], 999)
        self.assertEqual(header["capture_session_id"], "capture-test-001")
        self.assertEqual(header["device_model"], DEVICE_IDENTITY[0])
        self.assertEqual(header["device_serial"], DEVICE_IDENTITY[1])
        self.assertEqual(header["device_firmware"], DEVICE_IDENTITY[2])
        self.assertEqual(header["color_registration"], "aligned_to_depth")
        self.assertEqual(header["color_shape"], [2, 3, 3])
        self.assertEqual(header["color_dtype"], "uint8")
        self.assertEqual(header["color_encoding"], "bgr8")
        self.assertEqual(header["color_frame_number"], 17)
        self.assertEqual(header["color_sensor_timestamp_ms"], 125.0)
        self.assertEqual(header["depth_timestamp_domain"], TIMESTAMP_DOMAIN)
        self.assertEqual(header["color_timestamp_domain"], TIMESTAMP_DOMAIN)
        self.assertEqual(header["pair_skew_ms"], 1.5)
        self.assertEqual(header["color_intrinsics"]["width"], 640)
        self.assertEqual(header["color_intrinsics"]["height"], 480)
        self.assertEqual(
            header["depth_to_color"]["translation_m"], [0.01, 0.0, 0.0]
        )

        restored_depth = np.frombuffer(
            zlib.decompress(depth_payload), dtype=np.uint16
        ).reshape(header["shape"])
        restored_color = np.frombuffer(
            zlib.decompress(color_payload), dtype=np.uint8
        ).reshape(header["color_shape"])
        np.testing.assert_array_equal(restored_depth, depth)
        np.testing.assert_array_equal(restored_color, color)

    def test_g1d2_rejects_color_that_is_not_on_native_depth_pixels(self) -> None:
        depth = np.ones((2, 3), dtype=np.uint16)
        unregistered_color = np.zeros((4, 6, 3), dtype=np.uint8)
        server = suite.PairedDepthColorTcpServer(
            "127.0.0.1",
            5604,
            5.0,
            1,
            calibration(3, 2),
            "capture-test-002",
            *DEVICE_IDENTITY,
        )
        with self.assertRaisesRegex(ValueError, "must match native depth shape"):
            server._record(
                (
                    7,
                    depth,
                    11,
                    123.5,
                    TIMESTAMP_DOMAIN,
                    unregistered_color,
                    17,
                    125.0,
                    TIMESTAMP_DOMAIN,
                    1.5,
                    999,
                )
            )

    def test_g1d2_rejects_mismatched_domains_or_declared_skew(self) -> None:
        depth = np.ones((2, 3), dtype=np.uint16)
        color = np.zeros((2, 3, 3), dtype=np.uint8)
        server = suite.PairedDepthColorTcpServer(
            "127.0.0.1",
            5604,
            5.0,
            1,
            calibration(3, 2),
            "capture-test-003",
            *DEVICE_IDENTITY,
        )
        base = (
            7,
            depth,
            11,
            123.5,
            TIMESTAMP_DOMAIN,
            color,
            17,
            125.0,
        )
        with self.assertRaisesRegex(RuntimeError, "domains differ"):
            server._record(
                base
                + (
                    "timestamp_domain.system_time",
                    1.5,
                    999,
                )
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            server._record(base + (TIMESTAMP_DOMAIN, 1.4, 999))

    def test_metric_server_write_timeout_and_thread_health_are_explicit(self) -> None:
        server = suite.MetricDepthTcpServer(
            "127.0.0.1", 5604, 5.0, 1, calibration(2, 2), 0.25
        )
        connection = mock.Mock()
        server.stop_event.set()
        server._serve(connection)
        connection.settimeout.assert_called_once_with(0.25)

        server.ready.set()
        server.stop_event.clear()
        with self.assertRaisesRegex(RuntimeError, "exited unexpectedly"):
            server.check()
        server.error = "record encoder failed"
        with self.assertRaisesRegex(RuntimeError, "record encoder failed"):
            server.check()

    def test_metric_server_reports_client_lifetime_without_touching_wire(self) -> None:
        server = suite.MetricDepthTcpServer(
            "127.0.0.1", 5604, 5.0, 1, calibration(2, 2)
        )
        server._mark_client_connected(("192.0.2.10", 40000))
        server._mark_record_sent(17)

        connected = server.diagnostics()
        self.assertTrue(connected.client_connected)
        self.assertEqual(connected.client_peer, "192.0.2.10:40000")
        self.assertEqual(connected.connection_sessions, 1)
        self.assertEqual(connected.records_sent, 1)
        self.assertEqual(connected.last_sent_sequence, 17)
        self.assertIsNotNone(connected.last_send_monotonic_ns)

        server._mark_client_disconnected("BrokenPipeError: test disconnect")
        disconnected = server.diagnostics()
        self.assertFalse(disconnected.client_connected)
        self.assertEqual(disconnected.client_peer, "")
        self.assertEqual(disconnected.client_disconnects, 1)
        self.assertEqual(
            disconnected.last_disconnect_reason,
            "BrokenPipeError: test disconnect",
        )
        self.assertIsNotNone(disconnected.last_disconnect_monotonic_ns)

    def test_imu_health_extension_keeps_v1_schema_and_expected_names(self) -> None:
        source = inspect.getsource(suite.run)
        self.assertIn('"schema": "g1-realsense-imu-v1"', source)
        for field in (
            "video_capture_age_ms",
            "frameset_callbacks",
            "depth_frames_seen",
            "ir_left_frames_seen",
            "ir_right_frames_seen",
            "motion_callbacks",
            "tcp_client_connected",
            "tcp_client_peer",
            "tcp_connection_sessions",
            "tcp_client_disconnects",
            "tcp_records_sent",
            "tcp_last_sent_sequence",
            "tcp_last_send_age_ms",
            "tcp_last_disconnect_age_ms",
            "tcp_last_disconnect_reason",
        ):
            self.assertIn(f'"{field}"', source)

    def test_paired_new_connection_discards_snapshot_and_waits_for_newer_sequence(
        self,
    ) -> None:
        depth = np.ones((2, 2), dtype=np.uint16)
        color = np.zeros((2, 2, 3), dtype=np.uint8)
        frozen = (
            7,
            depth,
            11,
            123.5,
            TIMESTAMP_DOMAIN,
            color,
            17,
            125.0,
            TIMESTAMP_DOMAIN,
            1.5,
            999,
        )
        newer = (
            8,
            depth,
            12,
            124.5,
            TIMESTAMP_DOMAIN,
            color,
            18,
            126.0,
            TIMESTAMP_DOMAIN,
            1.5,
            1_000,
        )
        server = suite.PairedDepthColorTcpServer(
            "127.0.0.1",
            5604,
            1000.0,
            1,
            calibration(2, 2),
            "capture-reconnect-test",
            *DEVICE_IDENTITY,
        )
        server._snapshot = mock.Mock(side_effect=[frozen, frozen, newer])
        server.stop_event = mock.Mock()
        server.stop_event.wait.side_effect = [False, False, True]
        connection = mock.Mock()

        server._serve(connection)

        connection.sendall.assert_called_once()
        payload = connection.sendall.call_args.args[0]
        _magic, header_size, _depth_size, _color_size = (
            suite.PAIRED_DEPTH_COLOR_PREFIX.unpack_from(payload)
        )
        header_start = suite.PAIRED_DEPTH_COLOR_PREFIX.size
        header = json.loads(
            payload[header_start : header_start + header_size].decode("utf-8")
        )
        self.assertEqual(header["sequence"], 8)

    def test_new_connection_never_replays_unchanged_snapshot(self) -> None:
        depth = np.ones((2, 2), dtype=np.uint16)
        frozen = (7, depth, 11, 123.5, 999)
        server = suite.MetricDepthTcpServer(
            "127.0.0.1", 5604, 1000.0, 1, calibration(2, 2)
        )
        server._snapshot = mock.Mock(side_effect=[frozen, frozen, frozen])
        server.stop_event = mock.Mock()
        server.stop_event.wait.side_effect = [False, False, True]
        connection = mock.Mock()

        server._serve(connection)

        connection.sendall.assert_not_called()

    def test_sender_contains_no_service_control_mechanism(self) -> None:
        tree = ast.parse(SENDER.read_text(encoding="utf-8"), filename=str(SENDER))
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)
        self.assertNotIn("subprocess", imported_modules)
        source = SENDER.read_text(encoding="utf-8")
        self.assertNotIn("systemctl", source)
        self.assertNotIn("service video_hub_pc4", source)


class CaptureProgressWatchdogTests(unittest.TestCase):
    def test_startup_guard_waits_until_bound_then_reports_independent_ages(self) -> None:
        start_ns = 1_000_000_000
        common = {
            "pipeline_started_monotonic_ns": start_ns,
            "video_seq": 0,
            "last_video_monotonic_ns": None,
            "startup_timeout_s": 10.0,
            "stall_timeout_s": 5.0,
            "frameset_callbacks": 4,
            "depth_frames_seen": 0,
            "ir_left_frames_seen": 4,
            "ir_right_frames_seen": 0,
            "motion_callbacks": 20,
            "last_frameset_monotonic_ns": start_ns + 9_000_000_000,
            "last_depth_monotonic_ns": None,
            "last_ir_left_monotonic_ns": start_ns + 9_000_000_000,
            "last_ir_right_monotonic_ns": None,
            "last_motion_monotonic_ns": start_ns + 9_900_000_000,
        }
        self.assertIsNone(
            suite._capture_progress_error(
                now_monotonic_ns=start_ns + 10_000_000_000,
                **common,
            )
        )

        error = suite._capture_progress_error(
            now_monotonic_ns=start_ns + 10_100_000_000,
            **common,
        )
        self.assertIn("video startup timed out", error)
        self.assertIn("frameset_age=1.100s", error)
        self.assertIn("depth_age=never", error)
        self.assertIn("ir_left_age=1.100s", error)
        self.assertIn("ir_right_age=never", error)
        self.assertIn("motion_age=0.200s", error)
        self.assertIn("did not reset the camera", error)

    def test_stall_guard_does_not_let_fresh_motion_mask_frozen_video(self) -> None:
        now_ns = 20_000_000_000
        error = suite._capture_progress_error(
            now_monotonic_ns=now_ns,
            pipeline_started_monotonic_ns=1_000_000_000,
            video_seq=8511,
            last_video_monotonic_ns=14_900_000_000,
            startup_timeout_s=10.0,
            stall_timeout_s=5.0,
            frameset_callbacks=8511,
            depth_frames_seen=8511,
            ir_left_frames_seen=8511,
            ir_right_frames_seen=8511,
            motion_callbacks=100_000,
            last_frameset_monotonic_ns=14_900_000_000,
            last_depth_monotonic_ns=14_900_000_000,
            last_ir_left_monotonic_ns=14_900_000_000,
            last_ir_right_monotonic_ns=14_900_000_000,
            last_motion_monotonic_ns=19_999_000_000,
        )

        self.assertIn("video stalled", error)
        self.assertIn("5.100s", error)
        self.assertIn("motion_age=0.001s", error)

    def test_recent_complete_video_progress_is_healthy(self) -> None:
        self.assertIsNone(
            suite._capture_progress_error(
                now_monotonic_ns=20_000_000_000,
                pipeline_started_monotonic_ns=1_000_000_000,
                video_seq=1,
                last_video_monotonic_ns=19_900_000_000,
                startup_timeout_s=10.0,
                stall_timeout_s=5.0,
                frameset_callbacks=1,
                depth_frames_seen=1,
                ir_left_frames_seen=1,
                ir_right_frames_seen=1,
                motion_callbacks=1,
                last_frameset_monotonic_ns=19_900_000_000,
                last_depth_monotonic_ns=19_900_000_000,
                last_ir_left_monotonic_ns=19_900_000_000,
                last_ir_right_monotonic_ns=19_900_000_000,
                last_motion_monotonic_ns=19_950_000_000,
            )
        )


if __name__ == "__main__":
    unittest.main()
