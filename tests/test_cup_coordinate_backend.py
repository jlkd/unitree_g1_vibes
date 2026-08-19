from __future__ import annotations

import socket
import threading
import unittest
import math

import numpy as np

import cup_coordinate_backend as backend
from jetson_realsense_suite import MetricDepthTcpServer


def calibration(width: int, height: int) -> dict:
    intrinsics = {
        "width": width,
        "height": height,
        "fx": 10.0,
        "fy": 10.0,
        "ppx": (width - 1) / 2,
        "ppy": (height - 1) / 2,
        "model": "none",
        "coeffs": [0.0] * 5,
    }
    return {
        "depth_scale_m": 0.001,
        "depth_intrinsics": dict(intrinsics),
        "color_intrinsics": dict(intrinsics),
        "depth_to_color": {
            "rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "translation_m": [0.0, 0.0, 0.0],
        },
    }


class CupCoordinateBackendTests(unittest.TestCase):
    def test_metric_depth_protocol_round_trip(self) -> None:
        depth = np.arange(120, dtype=np.uint16).reshape((10, 12))
        sender = MetricDepthTcpServer("127.0.0.1", 0, 5.0, 1, calibration(12, 10))
        record = sender._record((7, depth, 42, 123.5, 999))
        first, second = socket.socketpair()
        thread = threading.Thread(
            target=lambda: (second.sendall(record), second.close()), daemon=True
        )
        thread.start()
        header, received = backend.receive_depth_record(first)
        first.close()
        thread.join(timeout=1.0)
        self.assertEqual(header["sequence"], 7)
        self.assertEqual(header["frame_number"], 42)
        np.testing.assert_array_equal(received, depth)

    def test_identity_projection_reports_one_metre(self) -> None:
        depth = np.full((10, 12), 1000, dtype=np.uint16)
        snapshot = backend.DepthSnapshot(calibration(12, 10), depth, 0.0)
        estimate = backend.depth_points_in_color_roi(snapshot, (0, 0, 11, 9), 3.0)
        self.assertIsNotNone(estimate)
        point = estimate["point_camera_optical_m"]
        self.assertAlmostEqual(point[0], 0.0, places=6)
        self.assertAlmostEqual(point[1], 0.0, places=6)
        self.assertAlmostEqual(point[2], 1.0, places=6)

    def test_zero_waist_transform_is_rigid(self) -> None:
        transform = backend.pelvis_from_camera_optical((0.0, 0.0, 0.0))
        np.testing.assert_allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12
        )
        np.testing.assert_allclose(transform[3], [0.0, 0.0, 0.0, 1.0])

    def test_stabilized_rotation_removes_world_yaw(self) -> None:
        first = backend.stabilized_from_pelvis_rotation((0.1, -0.2, 0.3))
        second = backend.stabilized_from_pelvis_rotation((0.1, -0.2, -1.1))
        np.testing.assert_allclose(first, second, atol=1e-12)

    def test_z_only_calibration_preserves_gravity_aligned_xy(self) -> None:
        camera_point = np.asarray((0.0153, -0.1387, 0.4949, 1.0))
        waist_q = tuple(math.radians(value) for value in (-0.29, -0.45, -2.44))
        imu_rpy = tuple(math.radians(value) for value in (0.52, 2.42, 0.18))
        config = backend.load_stabilized_calibration(
            backend.DEFAULT_STABILIZED_CALIBRATION
        )
        uncorrected_transform = backend.stabilized_from_camera_optical(
            backend.pelvis_from_camera_optical(waist_q),
            imu_rpy,
            (0.0, 0.0, 0.0),
        )
        corrected_transform = backend.stabilized_from_camera_optical(
            backend.pelvis_from_camera_optical(waist_q),
            imu_rpy,
            config["translation_m"],
        )
        uncorrected = (uncorrected_transform @ camera_point)[:3]
        corrected = (corrected_transform @ camera_point)[:3]
        self.assertEqual(config["correction_mode"], "z_only_height")
        np.testing.assert_allclose(config["translation_m"], [0.0, 0.0, 0.0279])
        np.testing.assert_allclose(
            corrected - uncorrected,
            [0.0, 0.0, 0.0279],
            atol=1e-12,
        )

    def test_border_touching_detection_is_not_localized(self) -> None:
        detection = {
            "bbox_xyxy": [0.0, 20.0, 80.0, 180.0],
            "center_uv": [40.0, 100.0],
            "confidence": 0.9,
            "confirmed": True,
        }
        display, localization, reason = backend.select_targets(
            [detection], 640, 480, 3.0
        )
        self.assertIs(display, detection)
        self.assertIsNone(localization)
        self.assertIn("border", reason)


if __name__ == "__main__":
    unittest.main()
