"""Pure data helpers for passive static cup-coordinate calibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def sample_from_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not payload or not payload.get("stable"):
        return None
    camera = payload.get("point_camera_optical_m")
    pelvis = payload.get("point_base_pelvis_m")
    stabilized_uncorrected = payload.get("point_base_stabilized_uncorrected_m")
    stabilized = payload.get("point_base_stabilized_m")
    target = payload.get("target") or {}
    if not (
        isinstance(camera, list)
        and len(camera) == 3
        and isinstance(pelvis, list)
        and len(pelvis) == 3
    ):
        return None
    values = [*camera, *pelvis]
    if isinstance(stabilized, list) and len(stabilized) == 3:
        values.extend(stabilized)
    else:
        stabilized = None
    if not all(math.isfinite(float(value)) for value in values):
        return None
    sample = {
        "timestamp_unix_s": float(payload.get("timestamp_unix_s", 0.0)),
        "camera_xyz_m": [float(value) for value in camera],
        "pelvis_xyz_m": [float(value) for value in pelvis],
        # Keep the archive field for compatibility with its analysis tools.
        "base_xyz_m": [float(value) for value in pelvis],
        "confidence": float(target.get("confidence", 0.0)),
        "center_uv": [float(value) for value in target.get("center_uv", (0.0, 0.0))],
        "depth_m": float(payload.get("depth_m", 0.0)),
        "depth_mad_m": float(payload.get("depth_mad_m", 0.0)),
        "depth_age_s": float(payload.get("depth_age_s", 0.0)),
        "waist_q_rad": [
            float(value) for value in payload.get("waist_q_rad", (0.0, 0.0, 0.0))
        ],
        "pelvis_imu_rpy_rad": [
            float(value)
            for value in payload.get("pelvis_imu_rpy_rad", (0.0, 0.0, 0.0))
        ],
    }
    if stabilized is not None:
        sample["stabilized_xyz_m"] = [float(value) for value in stabilized]
    if isinstance(stabilized_uncorrected, list) and len(stabilized_uncorrected) == 3:
        sample["stabilized_uncorrected_xyz_m"] = [
            float(value) for value in stabilized_uncorrected
        ]
    return sample


def _vector_stats(values: np.ndarray) -> dict[str, list[float]]:
    ddof = 1 if len(values) > 1 else 0
    return {
        "mean_m": values.mean(axis=0).tolist(),
        "std_m": values.std(axis=0, ddof=ddof).tolist(),
        "peak_to_peak_m": np.ptp(values, axis=0).tolist(),
        "min_m": values.min(axis=0).tolist(),
        "max_m": values.max(axis=0).tolist(),
    }


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("at least one coordinate sample is required")
    camera = np.asarray([sample["camera_xyz_m"] for sample in samples], dtype=float)
    pelvis = np.asarray(
        [
            sample["pelvis_xyz_m"]
            if "pelvis_xyz_m" in sample
            else sample["base_xyz_m"]
            for sample in samples
        ],
        dtype=float,
    )
    confidence = np.asarray([sample["confidence"] for sample in samples], dtype=float)
    depth = np.asarray([sample["depth_m"] for sample in samples], dtype=float)
    depth_mad = np.asarray([sample["depth_mad_m"] for sample in samples], dtype=float)
    timestamps = np.asarray([sample["timestamp_unix_s"] for sample in samples], dtype=float)
    summary = {
        "sample_count": len(samples),
        "duration_s": float(max(0.0, timestamps.max() - timestamps.min())),
        "camera": _vector_stats(camera),
        "pelvis": _vector_stats(pelvis),
        "base": _vector_stats(pelvis),
        "confidence_mean": float(confidence.mean()),
        "confidence_min": float(confidence.min()),
        "depth_mean_m": float(depth.mean()),
        "depth_std_m": float(depth.std(ddof=1 if len(depth) > 1 else 0)),
        "depth_mad_median_m": float(np.median(depth_mad)),
    }
    if all("stabilized_xyz_m" in sample for sample in samples):
        stabilized = np.asarray(
            [sample["stabilized_xyz_m"] for sample in samples], dtype=float
        )
        summary["stabilized"] = _vector_stats(stabilized)
    if all("stabilized_uncorrected_xyz_m" in sample for sample in samples):
        stabilized_uncorrected = np.asarray(
            [sample["stabilized_uncorrected_xyz_m"] for sample in samples], dtype=float
        )
        summary["stabilized_uncorrected"] = _vector_stats(stabilized_uncorrected)
    return summary


def fit_rigid_transform(
    predicted_xyz: list[list[float]], measured_xyz: list[list[float]]
) -> dict[str, Any]:
    """Fit measured = R * predicted + t with a Kabsch rigid transform."""

    predicted = np.asarray(predicted_xyz, dtype=float)
    measured = np.asarray(measured_xyz, dtype=float)
    if predicted.shape != measured.shape or predicted.ndim != 2 or predicted.shape[1] != 3:
        raise ValueError("predicted and measured points must both have shape (N,3)")
    if len(predicted) < 3:
        raise ValueError("at least three point pairs are required")
    predicted_center = predicted.mean(axis=0)
    measured_center = measured.mean(axis=0)
    predicted_zero = predicted - predicted_center
    measured_zero = measured - measured_center
    if np.linalg.matrix_rank(predicted_zero) < 2:
        raise ValueError("calibration points must not be collinear")
    covariance = predicted_zero.T @ measured_zero
    left, _singular, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[-1, :] *= -1
        rotation = right_t.T @ left.T
    translation = measured_center - rotation @ predicted_center
    fitted = (rotation @ predicted.T).T + translation
    residuals = measured - fitted
    distances = np.linalg.norm(residuals, axis=1)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return {
        "point_count": len(predicted),
        "T_measured_from_predicted": transform.tolist(),
        "rmse_m": float(np.sqrt(np.mean(distances**2))),
        "max_error_m": float(distances.max()),
        "residual_xyz_m": residuals.tolist(),
    }
