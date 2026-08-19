#!/usr/bin/env python3
"""Read-only FOYES cup detection and static RGB-D coordinate helpers.

This module contains no Unitree command publisher.  It combines an OpenCV-DNN
ONNX detector, the metric-depth TCP protocol, ``rt/lowstate`` waist feedback,
and the initial G1 URDF camera transform used by the supplied handoff.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Any
import zlib

import numpy as np


MAGIC = b"G1D1"
RECORD_PREFIX = struct.Struct("!4sII")
MAX_HEADER_BYTES = 100_000
MAX_COMPRESSED_BYTES = 20_000_000
MAX_DEPTH_BYTES = 50_000_000

# Initial pelvis-to-camera chain copied from the handed-off G1 URDF
# interpretation.  It is suitable for coordinate-direction validation only;
# physical camera-to-base calibration is still required for grasping.
CAMERA_MOUNT_PITCH_RAD = 0.8307767239493009
CAMERA_MOUNT_XYZ_M = (0.0576235, 0.01753, 0.41987)
WAIST_ROLL_ORIGIN_M = (-0.0039635, 0.0, 0.035)
WAIST_PITCH_ORIGIN_M = (0.0, 0.0, 0.019)
DEFAULT_STABILIZED_CALIBRATION = (
    Path(__file__).resolve().parent / "calibration/g1_rgbd_calibration.json"
)


def _box_iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    ax1, ay1, ax2, ay2 = first["bbox_xyxy"]
    bx1, by1, bx2, by2 = second["bbox_xyxy"]
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def suppress_duplicates(
    detections: list[dict[str, Any]], threshold: float = 0.70
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        if all(_box_iou(detection, previous) < threshold for previous in kept):
            kept.append(detection)
    return kept


class FoyesCupOnnxDetector:
    """Run the supplied single-class YOLO26 ONNX export through OpenCV DNN."""

    def __init__(
        self,
        cv2: Any,
        model_path: str,
        input_size: int = 640,
        candidate_confidence: float = 0.25,
        confirm_confidence: float = 0.50,
    ) -> None:
        self.cv2 = cv2
        self.model_path = model_path
        self.input_size = int(input_size)
        self.candidate_confidence = float(candidate_confidence)
        self.confirm_confidence = float(confirm_confidence)
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.last_inference_s = 0.0

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = frame.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = self.cv2.resize(
            frame, (resized_width, resized_height), interpolation=self.cv2.INTER_LINEAR
        )
        pad_x = (self.input_size - resized_width) / 2.0
        pad_y = (self.input_size - resized_height) / 2.0
        left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
        top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
        padded = self.cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            self.cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return padded, scale, float(left), float(top)

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("detector expects a BGR image")
        padded, scale, pad_x, pad_y = self._letterbox(frame)
        blob = self.cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        started = time.monotonic()
        output = np.asarray(self.net.forward())
        self.last_inference_s = time.monotonic() - started
        if output.ndim == 3 and output.shape[0] == 1:
            output = output[0]
        if output.ndim != 2 or output.shape[1] < 6:
            raise RuntimeError(f"unexpected ONNX detector output shape: {output.shape}")

        height, width = frame.shape[:2]
        detections: list[dict[str, Any]] = []
        for row in output:
            confidence = float(row[4])
            class_id = int(round(float(row[5])))
            if confidence < self.candidate_confidence or class_id != 0:
                continue
            x1 = float(np.clip((float(row[0]) - pad_x) / scale, 0.0, width - 1.0))
            y1 = float(np.clip((float(row[1]) - pad_y) / scale, 0.0, height - 1.0))
            x2 = float(np.clip((float(row[2]) - pad_x) / scale, 0.0, width - 1.0))
            y2 = float(np.clip((float(row[3]) - pad_y) / scale, 0.0, height - 1.0))
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                continue
            detections.append(
                {
                    "class_id": 0,
                    "class": "foyes_cup",
                    "confidence": confidence,
                    "confirmed": confidence >= self.confirm_confidence,
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "center_uv": [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
                }
            )
        return suppress_duplicates(detections)


def recv_exact(connection: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        chunk = connection.recv(length - len(chunks))
        if not chunk:
            raise ConnectionError("depth connection closed")
        chunks.extend(chunk)
    return bytes(chunks)


def receive_depth_record(connection: socket.socket) -> tuple[dict[str, Any], np.ndarray]:
    magic, header_length, payload_length = RECORD_PREFIX.unpack(
        recv_exact(connection, RECORD_PREFIX.size)
    )
    if magic != MAGIC:
        raise ValueError(f"invalid depth record magic: {magic!r}")
    if not 2 <= header_length <= MAX_HEADER_BYTES:
        raise ValueError("invalid depth header length")
    if not 1 <= payload_length <= MAX_COMPRESSED_BYTES:
        raise ValueError("invalid compressed depth length")
    header = json.loads(recv_exact(connection, header_length).decode("utf-8"))
    shape_value = header.get("shape", [])
    if header.get("dtype") != "uint16" or len(shape_value) != 2:
        raise ValueError("unsupported depth payload metadata")
    shape = tuple(int(value) for value in shape_value)
    if any(value <= 0 or value > 4096 for value in shape):
        raise ValueError(f"invalid depth shape: {shape}")
    expected = math.prod(shape) * np.dtype(np.uint16).itemsize
    if expected > MAX_DEPTH_BYTES:
        raise ValueError("depth frame is too large")
    raw = zlib.decompress(recv_exact(connection, payload_length))
    if len(raw) != expected:
        raise ValueError(f"depth byte count {len(raw)} != {expected}")
    return header, np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()


@dataclass(frozen=True)
class DepthSnapshot:
    header: dict[str, Any]
    depth: np.ndarray
    received_monotonic: float


class DepthReceiver:
    def __init__(self, host: str, port: int, interface: str) -> None:
        self.host = host
        self.port = int(port)
        self.interface = interface
        self._lock = threading.Lock()
        self._snapshot: DepthSnapshot | None = None
        self._error: str | None = "not connected"
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="g1-metric-depth-receiver", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def snapshot(self) -> DepthSnapshot | None:
        with self._lock:
            return self._snapshot

    def error(self) -> str | None:
        with self._lock:
            return self._error

    def _set_error(self, value: str | None) -> None:
        with self._lock:
            self._error = value

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
                    try:
                        connection.setsockopt(
                            socket.SOL_SOCKET, socket.SO_BINDTODEVICE, self.interface.encode() + b"\0"
                        )
                    except (AttributeError, PermissionError, OSError):
                        # The route check in the UI still protects normal use on
                        # systems where SO_BINDTODEVICE is unavailable.
                        pass
                    connection.settimeout(2.0)
                    connection.connect((self.host, self.port))
                    connection.settimeout(3.0)
                    self._set_error(None)
                    while not self._stop.is_set():
                        header, depth = receive_depth_record(connection)
                        with self._lock:
                            self._snapshot = DepthSnapshot(header, depth, time.monotonic())
            except (ConnectionError, OSError, ValueError, json.JSONDecodeError, zlib.error) as exc:
                self._set_error(str(exc))
                self._stop.wait(0.5)


@dataclass(frozen=True)
class WaistSnapshot:
    q: tuple[float, float, float]
    pelvis_imu_rpy: tuple[float, float, float]
    received_monotonic: float


class WaistMonitor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: WaistSnapshot | None = None

    def handle(self, message: Any) -> None:
        q = tuple(float(message.motor_state[index].q) for index in range(12, 15))
        pelvis_imu_rpy = tuple(float(value) for value in message.imu_state.rpy)
        with self._lock:
            self._snapshot = WaistSnapshot(q, pelvis_imu_rpy, time.monotonic())

    def snapshot(self) -> WaistSnapshot | None:
        with self._lock:
            return self._snapshot


def _rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


def _rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def _homogeneous(
    rotation: np.ndarray | None = None,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    transform = np.eye(4)
    if rotation is not None:
        transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def pelvis_from_camera_optical(waist_q: tuple[float, float, float]) -> np.ndarray:
    """Return the initial pelvis<-color-optical transform for current waist q."""

    yaw, roll, pitch = waist_q
    link_from_optical = np.asarray(((0, 0, 1), (-1, 0, 0), (0, -1, 0)), dtype=float)
    return (
        _homogeneous(_rotation_z(yaw))
        @ _homogeneous(_rotation_x(roll), WAIST_ROLL_ORIGIN_M)
        @ _homogeneous(_rotation_y(pitch), WAIST_PITCH_ORIGIN_M)
        @ _homogeneous(_rotation_y(CAMERA_MOUNT_PITCH_RAD), CAMERA_MOUNT_XYZ_M)
        @ _homogeneous(link_from_optical)
    )


def stabilized_from_pelvis_rotation(
    pelvis_imu_rpy: tuple[float, float, float]
) -> np.ndarray:
    """Return yaw-preserving, gravity-aligned base_stabilized<-pelvis rotation.

    Unitree reports pelvis roll, pitch, yaw in ``rt/lowstate``. Applying the
    world attitude and removing world yaw keeps robot heading as X while
    making X/Y horizontal and Z parallel to gravity.
    """

    roll, pitch, yaw = pelvis_imu_rpy
    world_from_pelvis = _rotation_z(yaw) @ _rotation_y(pitch) @ _rotation_x(roll)
    return _rotation_z(-yaw) @ world_from_pelvis


def load_stabilized_calibration(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    translation = payload.get("translation_m")
    if not isinstance(translation, list) or len(translation) != 3:
        raise ValueError("stabilized calibration translation_m must contain three values")
    values = [float(value) for value in translation]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("stabilized calibration translation_m must be finite")
    if payload.get("correction_mode") == "z_only_height" and any(
        abs(value) > 1e-12 for value in values[:2]
    ):
        raise ValueError("z_only_height calibration must leave X/Y translation at zero")
    return {**payload, "translation_m": values}


def stabilized_from_camera_optical(
    pelvis_from_camera: np.ndarray,
    pelvis_imu_rpy: tuple[float, float, float],
    translation_m: list[float] | tuple[float, float, float],
) -> np.ndarray:
    """Return configured base_stabilized<-camera-optical transform."""

    stabilized_from_pelvis = _homogeneous(
        stabilized_from_pelvis_rotation(pelvis_imu_rpy)
    )
    calibration_translation = _homogeneous(
        translation=tuple(float(value) for value in translation_m)
    )
    return calibration_translation @ stabilized_from_pelvis @ pelvis_from_camera


def camera_roi_from_box(box: list[float]) -> tuple[float, float, float, float]:
    """Use the bottle lid region, which is less likely to include table depth."""

    x1, y1, x2, y2 = (float(value) for value in box)
    width, height = x2 - x1, y2 - y1
    return x1 + 0.15 * width, y1 + 0.03 * height, x2 - 0.15 * width, y1 + 0.30 * height


def depth_points_in_color_roi(
    snapshot: DepthSnapshot,
    roi: tuple[float, float, float, float],
    max_depth_m: float,
) -> dict[str, Any] | None:
    header, depth_raw = snapshot.header, snapshot.depth
    scale = float(header["depth_scale_m"])
    depth_intrinsics = header["depth_intrinsics"]
    color_intrinsics = header["color_intrinsics"]
    extrinsics = header["depth_to_color"]
    depth_m = depth_raw.astype(np.float32) * scale
    valid = np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= max_depth_m)
    vv, uu = np.nonzero(valid)
    if len(uu) < 20:
        return None
    z = depth_m[vv, uu].astype(np.float64)
    x = (uu - float(depth_intrinsics["ppx"])) / float(depth_intrinsics["fx"]) * z
    y = (vv - float(depth_intrinsics["ppy"])) / float(depth_intrinsics["fy"]) * z
    points_depth = np.vstack((x, y, z))
    rotation = np.asarray(extrinsics["rotation"], dtype=float).reshape((3, 3), order="F")
    translation = np.asarray(extrinsics["translation_m"], dtype=float).reshape((3, 1))
    points_color = rotation @ points_depth + translation
    with np.errstate(divide="ignore", invalid="ignore"):
        uc = (
            float(color_intrinsics["fx"]) * points_color[0] / points_color[2]
            + float(color_intrinsics["ppx"])
        )
        vc = (
            float(color_intrinsics["fy"]) * points_color[1] / points_color[2]
            + float(color_intrinsics["ppy"])
        )
    x1, y1, x2, y2 = roi
    selected = (
        (points_color[2] > 0.05)
        & np.isfinite(uc)
        & np.isfinite(vc)
        & (uc >= x1)
        & (uc <= x2)
        & (vc >= y1)
        & (vc <= y2)
    )
    points = points_color[:, selected].T
    if len(points) < 20:
        return None
    median_z = float(np.median(points[:, 2]))
    mad_z = float(np.median(np.abs(points[:, 2] - median_z)))
    foreground = points[np.abs(points[:, 2] - median_z) <= max(0.03, 4.0 * mad_z)]
    if len(foreground) < 12:
        return None
    point = np.median(foreground, axis=0)
    point_u = (
        float(color_intrinsics["fx"]) * float(point[0]) / float(point[2])
        + float(color_intrinsics["ppx"])
    )
    point_v = (
        float(color_intrinsics["fy"]) * float(point[1]) / float(point[2])
        + float(color_intrinsics["ppy"])
    )
    return {
        "point_camera_optical_m": [float(value) for value in point],
        "point_color_uv": [point_u, point_v],
        "depth_m": float(point[2]),
        "depth_mad_m": mad_z,
        "projected_samples": int(len(points)),
        "inlier_samples": int(len(foreground)),
        "roi_rgb_xyxy": [float(value) for value in roi],
    }


def select_targets(
    detections: list[dict[str, Any]], width: int, height: int, border_margin: float
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    unique = suppress_duplicates(detections)
    confirmed = [item for item in unique if item["confirmed"]]
    eligible = []
    for item in confirmed:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        if (
            x1 > border_margin
            and y1 > border_margin
            and x2 < width - border_margin
            and y2 < height - border_margin
        ):
            eligible.append(item)
    localization_target = eligible[0] if eligible else None
    display_target = localization_target or (confirmed[0] if confirmed else None)
    reason = None
    if display_target is not None and localization_target is None:
        reason = "bbox touches image border; move the whole cup inside the image"
    return display_target, localization_target, reason


class TargetStability:
    def __init__(self, required: int = 3, max_jump_px: float = 80.0) -> None:
        self.required = int(required)
        self.max_jump_px = float(max_jump_px)
        self.count = 0
        self.center: tuple[float, float] | None = None

    def update(self, target: dict[str, Any] | None) -> int:
        if target is None:
            self.count = 0
            self.center = None
            return 0
        center = tuple(float(value) for value in target["center_uv"])
        self.count = (
            1
            if self.center is None or math.dist(center, self.center) > self.max_jump_px
            else self.count + 1
        )
        self.center = center
        return self.count


__all__ = [
    "DepthReceiver",
    "DepthSnapshot",
    "FoyesCupOnnxDetector",
    "TargetStability",
    "WaistMonitor",
    "camera_roi_from_box",
    "depth_points_in_color_roi",
    "load_stabilized_calibration",
    "pelvis_from_camera_optical",
    "receive_depth_record",
    "select_targets",
    "stabilized_from_camera_optical",
    "stabilized_from_pelvis_rotation",
]
