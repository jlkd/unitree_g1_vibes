from __future__ import annotations

import unittest

import numpy as np

import static_calibration as calibration


class StaticCalibrationTests(unittest.TestCase):
    def test_summary_reports_millimetre_scale_repeatability(self) -> None:
        samples = []
        for index, delta in enumerate((-0.002, -0.001, 0.0, 0.001, 0.002)):
            samples.append(
                {
                    "timestamp_unix_s": float(index),
                    "camera_xyz_m": [0.1 + delta, -0.2, 0.6],
                    "pelvis_xyz_m": [0.5 + delta, 0.3, 0.2],
                    "base_xyz_m": [0.5 + delta, 0.3, 0.2],
                    "stabilized_xyz_m": [0.49 + delta, 0.31, 0.17],
                    "confidence": 0.9,
                    "depth_m": 0.6 + delta,
                    "depth_mad_m": 0.005,
                }
            )
        summary = calibration.summarize_samples(samples)
        self.assertEqual(summary["sample_count"], 5)
        np.testing.assert_allclose(
            summary["stabilized"]["mean_m"], (0.49, 0.31, 0.17), atol=1e-12
        )
        self.assertLess(summary["stabilized"]["std_m"][0], 0.002)

    def test_rigid_fit_recovers_known_transform(self) -> None:
        predicted = np.asarray(
            ((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.4, 0.0), (0.2, 0.1, 0.2))
        )
        angle = np.deg2rad(8.0)
        rotation = np.asarray(
            (
                (np.cos(angle), -np.sin(angle), 0.0),
                (np.sin(angle), np.cos(angle), 0.0),
                (0.0, 0.0, 1.0),
            )
        )
        translation = np.asarray((0.02, -0.03, 0.01))
        measured = (rotation @ predicted.T).T + translation
        result = calibration.fit_rigid_transform(predicted.tolist(), measured.tolist())
        transform = np.asarray(result["T_measured_from_predicted"])
        np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-10)
        np.testing.assert_allclose(transform[:3, 3], translation, atol=1e-10)
        self.assertLess(result["rmse_m"], 1e-10)


if __name__ == "__main__":
    unittest.main()
