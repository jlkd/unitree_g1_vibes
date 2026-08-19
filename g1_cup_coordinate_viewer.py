#!/usr/bin/env python3
"""Passive G1 RGB-D cup detector and static coordinate viewer.

The viewer consumes Unitree's stock RGB multicast, metric Z16 depth from
``jetson_realsense_suite.py``, and the read-only ``rt/lowstate`` waist angles.
It contains no locomotion, arm, hand, or low-command publisher.

The pelvis coordinates use an initial URDF transform.  They are useful for
checking axis directions and repeatability, but are not grasp-ready until the
physical camera extrinsics have been calibrated on this robot.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np

import cup_coordinate_backend as backend
import rgb_depth_viewer as camera
import static_calibration as calibration


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models/foyes_cup_robust_v2/foyes_cup_robust_v2.onnx"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Passive G1 robust cup RGB-D coordinate viewer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iface", default="eno2")
    parser.add_argument("--rgb-group", default="230.1.1.1")
    parser.add_argument("--rgb-port", type=int, default=1720)
    parser.add_argument("--depth-host", default="192.168.123.164")
    parser.add_argument("--depth-port", type=int, default=5604)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--stabilized-calibration",
        type=Path,
        default=backend.DEFAULT_STABILIZED_CALIBRATION,
    )
    parser.add_argument("--candidate-confidence", type=float, default=0.25)
    parser.add_argument("--confirm-confidence", type=float, default=0.50)
    parser.add_argument("--inference-hz", type=float, default=8.0)
    parser.add_argument("--stable-frames", type=int, default=3)
    parser.add_argument("--max-center-jump-px", type=float, default=80.0)
    parser.add_argument("--border-margin-px", type=float, default=3.0)
    parser.add_argument("--max-depth-age", type=float, default=0.5)
    parser.add_argument("--max-waist-age", type=float, default=0.2)
    parser.add_argument("--max-depth-m", type=float, default=3.0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--demo", action="store_true", help="offline UI; opens no network or DDS")
    parser.add_argument("--auto-close-seconds", type=float, default=0.0)
    parser.add_argument("--auto-record-seconds", type=float, default=0.0)
    parser.add_argument("--auto-record-label", default="center")
    return parser


def restore_qt_plugin_path(QtCore: Any) -> None:
    plugins = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(plugins, "platforms")
    if "site-packages/cv2" in os.environ.get("QT_PLUGIN_PATH", ""):
        os.environ.pop("QT_PLUGIN_PATH", None)


def demo_payload(
    stabilized_calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if stabilized_calibration is None:
        stabilized_calibration = backend.load_stabilized_calibration(
            backend.DEFAULT_STABILIZED_CALIBRATION
        )
    correction = stabilized_calibration["translation_m"]
    waist = (math.radians(12.0), math.radians(-1.0), math.radians(2.0))
    pelvis_imu_rpy = (math.radians(1.8), math.radians(3.9), math.radians(43.5))
    transform = backend.pelvis_from_camera_optical(waist)
    uncorrected_stabilized_transform = backend.stabilized_from_camera_optical(
        transform, pelvis_imu_rpy, (0.0, 0.0, 0.0)
    )
    stabilized_transform = backend.stabilized_from_camera_optical(
        transform, pelvis_imu_rpy, correction
    )
    camera_point = np.asarray((0.10, -0.05, 0.65, 1.0))
    pelvis_point = (transform @ camera_point)[:3]
    stabilized_point = (stabilized_transform @ camera_point)[:3]
    return {
        "target": {
            "class": "foyes_cup",
            "confidence": 0.93,
            "confirmed": True,
            "bbox_xyxy": [490.0, 170.0, 720.0, 560.0],
            "center_uv": [605.0, 365.0],
        },
        "stable": True,
        "stable_frames": 24,
        "localization_eligible": True,
        "localization_rejection_reason": None,
        "point_camera_optical_m": camera_point[:3].tolist(),
        "point_base_pelvis_m": pelvis_point.tolist(),
        "point_base_stabilized_uncorrected_m": (
            uncorrected_stabilized_transform @ camera_point
        )[:3].tolist(),
        "point_base_stabilized_m": stabilized_point.tolist(),
        "waist_q_rad": list(waist),
        "pelvis_imu_rpy_rad": list(pelvis_imu_rpy),
        "T_base_camera_optical": transform.tolist(),
        "T_base_stabilized_uncorrected_camera_optical": (
            uncorrected_stabilized_transform.tolist()
        ),
        "T_base_stabilized_camera_optical": stabilized_transform.tolist(),
        "depth_m": 0.65,
        "depth_mad_m": 0.004,
        "depth_age_s": 0.03,
        "waist_age_s": 0.01,
        "projected_samples": 1800,
        "inlier_samples": 1600,
        "roi_rgb_xyxy": list(backend.camera_roi_from_box([490.0, 170.0, 720.0, 560.0])),
        "point_color_uv": [605.0, 240.0],
        "depth_available": True,
        "depth_error": None,
        "stabilized_calibration_translation_m": correction,
        "stabilized_calibration_reference_xyz_m": stabilized_calibration.get(
            "source_measured_xyz_m"
        ),
        "stabilized_calibration_status": stabilized_calibration.get(
            "status", "loaded"
        ),
        "extrinsic_status": "pelvis URDF + IMU gravity alignment + Z-only height offset",
        "inference_ms": 12.0,
    }


def create_window_class(QtCore: Any, QtGui: Any, QtWidgets: Any, pg: Any, gl: Any):
    class Window(QtWidgets.QMainWindow):
        def __init__(
            self,
            args: argparse.Namespace,
            cv2: Any,
            Gst: Any,
            waist_monitor: backend.WaistMonitor | None,
            waist_subscriber: Any,
        ) -> None:
            super().__init__()
            self.args = args
            self.cv2 = cv2
            self.Gst = Gst
            self.waist_monitor = waist_monitor
            self.waist_subscriber = waist_subscriber
            self.shutdown_done = False
            self.last_rgb_count = -1
            self.last_inference = 0.0
            self.stabilized_calibration = backend.load_stabilized_calibration(
                args.stabilized_calibration
            )
            self.payload: dict[str, Any] | None = (
                demo_payload(self.stabilized_calibration) if args.demo else None
            )
            self.recording = False
            self.recording_deadline = 0.0
            self.recording_samples: list[dict[str, Any]] = []
            self.recording_last_timestamp: float | None = None
            self.calibration_records: list[dict[str, Any]] = []
            self.calibration_session_dir: Path | None = None
            self.auto_record_pending = args.auto_record_seconds > 0
            self.tracker = backend.TargetStability(args.stable_frames, args.max_center_jump_px)
            self.detector = backend.FoyesCupOnnxDetector(
                cv2,
                str(args.model.expanduser().resolve()),
                candidate_confidence=args.candidate_confidence,
                confirm_confidence=args.confirm_confidence,
            )
            self.rgb = None
            self.depth = None
            if not args.demo:
                self.rgb = camera.StreamState(
                    "RGB — Unitree video_hub_pc4",
                    camera._rgb_description(args.iface, args.rgb_group, args.rgb_port),
                )
                self.rgb.start(Gst)
                self.depth = backend.DepthReceiver(args.depth_host, args.depth_port, args.iface)
                self.depth.start()

            self.setWindowTitle("G1 Robust Cup RGB-D Coordinates — PASSIVE")
            self.resize(1780, 980)
            self.setStyleSheet("QMainWindow{background:#101318;color:#e6edf3}")
            root = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            self.setCentralWidget(root)

            left = QtWidgets.QWidget()
            left_layout = QtWidgets.QVBoxLayout(left)
            self.rgb_label = QtWidgets.QLabel("RGB — waiting")
            self.rgb_label.setMinimumSize(720, 405)
            self.rgb_label.setAlignment(QtCore.Qt.AlignCenter)
            self.rgb_label.setStyleSheet(
                "background:#050607;color:#9da7b3;border:1px solid #30363d"
            )
            left_layout.addWidget(self.rgb_label, 3)

            calibration_box = QtWidgets.QGroupBox("Static coordinate recording")
            calibration_box.setStyleSheet(
                "QGroupBox{color:#d7dde5;border:1px solid #30363d;"
                "margin-top:7px;padding-top:9px}"
            )
            calibration_layout = QtWidgets.QGridLayout(calibration_box)
            self.position_label = QtWidgets.QComboBox()
            self.position_label.setEditable(True)
            self.position_label.addItems(["center", "left", "right", "near", "far"])
            self.record_seconds = QtWidgets.QDoubleSpinBox()
            self.record_seconds.setRange(2.0, 60.0)
            self.record_seconds.setValue(10.0)
            self.record_seconds.setSuffix(" s")
            self.reference_enabled = QtWidgets.QCheckBox("measured stabilized XYZ")
            self.reference_spins = []
            for _axis in "XYZ":
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(-5.0, 5.0)
                spin.setDecimals(4)
                spin.setSingleStep(0.01)
                spin.setSuffix(" m")
                spin.setEnabled(False)
                self.reference_spins.append(spin)
            self.reference_enabled.toggled.connect(
                lambda checked: [spin.setEnabled(checked) for spin in self.reference_spins]
            )
            self.record_button = QtWidgets.QPushButton("Record stable XYZ")
            self.record_button.clicked.connect(self.toggle_recording)
            self.record_status = QtWidgets.QLabel(
                "Use several independently measured, non-collinear cup positions."
            )
            self.record_status.setWordWrap(True)
            self.record_status.setStyleSheet("color:#9da7b3")
            calibration_layout.addWidget(QtWidgets.QLabel("position"), 0, 0)
            calibration_layout.addWidget(self.position_label, 0, 1)
            calibration_layout.addWidget(QtWidgets.QLabel("duration"), 0, 2)
            calibration_layout.addWidget(self.record_seconds, 0, 3)
            calibration_layout.addWidget(self.reference_enabled, 1, 0, 1, 2)
            for index, (axis, spin) in enumerate(zip("XYZ", self.reference_spins)):
                calibration_layout.addWidget(QtWidgets.QLabel(axis), 1, 2 + index * 2)
                calibration_layout.addWidget(spin, 1, 3 + index * 2)
            calibration_layout.addWidget(self.record_button, 2, 0, 1, 2)
            calibration_layout.addWidget(self.record_status, 2, 2, 1, 5)
            left_layout.addWidget(calibration_box)

            self.state_label = QtWidgets.QLabel("Starting")
            self.state_label.setTextFormat(QtCore.Qt.RichText)
            self.state_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
            self.state_label.setWordWrap(True)
            self.state_label.setStyleSheet(
                "background:#161b22;color:#d7dde5;padding:14px;"
                "border:1px solid #30363d;font-family:monospace;font-size:14px"
            )
            left_layout.addWidget(self.state_label, 2)
            banner = QtWidgets.QLabel(
                "PASSIVE / STATIC VALIDATION — no locomotion or arm command publisher"
            )
            banner.setAlignment(QtCore.Qt.AlignCenter)
            banner.setStyleSheet(
                "background:#17351f;color:#7ee787;padding:9px;font-weight:bold"
            )
            left_layout.addWidget(banner)
            root.addWidget(left)

            right = QtWidgets.QWidget()
            right_layout = QtWidgets.QVBoxLayout(right)
            self.gl_view = gl.GLViewWidget()
            self.gl_view.setBackgroundColor((12, 15, 20, 255))
            self.gl_view.setCameraPosition(distance=1.7, elevation=24, azimuth=-48)
            grid = gl.GLGridItem()
            grid.setSize(2.0, 2.0)
            grid.setSpacing(0.1, 0.1)
            self.gl_view.addItem(grid)
            right_layout.addWidget(self.gl_view, 4)
            self.top_view = pg.PlotWidget(
                title="Top view in base_stabilized (X/Y horizontal, Z gravity-up)"
            )
            self.top_view.setBackground("#0c0f14")
            self.top_view.showGrid(x=True, y=True, alpha=0.25)
            self.top_view.setLabel("bottom", "Y left", "m")
            self.top_view.setLabel("left", "X forward", "m")
            self.top_view.setAspectLocked(True)
            self.top_view.setXRange(-0.8, 0.8)
            self.top_view.setYRange(-0.2, 1.2)
            self.top_line = self.top_view.plot(pen=pg.mkPen("#58a6ff", width=2))
            self.top_points = pg.ScatterPlotItem(size=14)
            self.top_view.addItem(self.top_points)
            right_layout.addWidget(self.top_view, 2)
            root.addWidget(right)
            root.setSizes([790, 990])

            self.base_axes = self._make_axes(np.eye(4), 0.22, 4)
            self.camera_axes = self._make_axes(np.eye(4), 0.14, 3)
            self.ray = gl.GLLinePlotItem(
                pos=np.empty((0, 3)), color=(1.0, 0.85, 0.15, 1.0), width=2
            )
            self.camera_point = gl.GLScatterPlotItem(
                pos=np.empty((0, 3)), color=(0.0, 0.85, 1.0, 1.0), size=12, pxMode=True
            )
            self.cup_point = gl.GLScatterPlotItem(
                pos=np.empty((0, 3)), color=(1.0, 0.75, 0.0, 1.0), size=18, pxMode=True
            )
            self.gl_view.addItem(self.ray)
            self.gl_view.addItem(self.camera_point)
            self.gl_view.addItem(self.cup_point)
            self.status = QtWidgets.QLabel("Starting")
            self.statusBar().addWidget(self.status, 1)
            self.statusBar().addPermanentWidget(QtWidgets.QLabel("X red · Y green · Z blue"))
            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(40)
            self.timer.timeout.connect(self.refresh)
            self.timer.start()

        def toggle_recording(self) -> None:
            if self.recording:
                self.finish_recording()
            else:
                self.start_recording()

        def start_recording(self) -> None:
            self.recording = True
            self.recording_deadline = time.monotonic() + float(self.record_seconds.value())
            self.recording_samples = []
            self.recording_last_timestamp = None
            self.record_button.setText("Stop and save")
            self.record_status.setText("Recording: waiting for stable RGB-D coordinates ...")

        def _ensure_calibration_session(self) -> Path:
            if self.calibration_session_dir is None:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                self.calibration_session_dir = ROOT / "telemetry/cup_calibration" / stamp
                self.calibration_session_dir.mkdir(parents=True, exist_ok=False)
            return self.calibration_session_dir

        def _calibration_candidate(self) -> dict[str, Any] | None:
            referenced = [
                record
                for record in self.calibration_records
                if record.get("measured_stabilized_xyz_m") is not None
            ]
            if len(referenced) < 3:
                return None
            try:
                return calibration.fit_rigid_transform(
                    [record["summary"]["stabilized"]["mean_m"] for record in referenced],
                    [record["measured_stabilized_xyz_m"] for record in referenced],
                )
            except ValueError as exc:
                return {
                    "status": "not_fit",
                    "reason": str(exc),
                    "point_count": len(referenced),
                }

        def finish_recording(self) -> None:
            if not self.recording:
                return
            self.recording = False
            self.record_button.setText("Record stable XYZ")
            if len(self.recording_samples) < 5:
                self.record_status.setText(
                    f"Recording failed: only {len(self.recording_samples)} stable samples."
                )
                return
            summary = calibration.summarize_samples(self.recording_samples)
            measured = (
                [float(spin.value()) for spin in self.reference_spins]
                if self.reference_enabled.isChecked()
                else None
            )
            record = {
                "position_label": self.position_label.currentText().strip() or "position",
                "created_unix_s": time.time(),
                "reference_frame": "base_stabilized",
                "measured_stabilized_xyz_m": measured,
                "summary": summary,
                "samples": self.recording_samples,
            }
            self.calibration_records.append(record)
            session_dir = self._ensure_calibration_session()
            with (session_dir / "measurements.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            candidate = self._calibration_candidate()
            session_payload = {
                "frame": (
                    "base_stabilized: pelvis origin, heading-preserving horizontal X/Y, "
                    "gravity-up Z"
                ),
                "record_count": len(self.calibration_records),
                "records": self.calibration_records,
                "calibration_candidate_not_applied": candidate,
            }
            (session_dir / "summary.json").write_text(
                json.dumps(session_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            stats = summary["stabilized"]
            std_mm = [value * 1000.0 for value in stats["std_m"]]
            mean = stats["mean_m"]
            quality = "PASS" if max(std_mm) <= 10.0 else "CHECK"
            self.record_status.setText(
                f"{quality} n={summary['sample_count']} "
                f"mean=({mean[0]:+.3f},{mean[1]:+.3f},{mean[2]:+.3f})m "
                f"std=({std_mm[0]:.1f},{std_mm[1]:.1f},{std_mm[2]:.1f})mm · "
                f"{session_dir}"
            )

        def update_recording(self, payload: dict[str, Any] | None) -> None:
            sample = calibration.sample_from_payload(payload)
            if self.auto_record_pending and sample is not None:
                self.auto_record_pending = False
                self.position_label.setCurrentText(self.args.auto_record_label)
                self.record_seconds.setValue(float(self.args.auto_record_seconds))
                self.start_recording()
            if not self.recording:
                return
            if sample is not None and sample["timestamp_unix_s"] != self.recording_last_timestamp:
                self.recording_samples.append(sample)
                self.recording_last_timestamp = sample["timestamp_unix_s"]
            remaining = max(0.0, self.recording_deadline - time.monotonic())
            self.record_status.setText(
                f"Recording {self.position_label.currentText()}: {remaining:.1f}s left, "
                f"stable samples={len(self.recording_samples)}"
            )
            if remaining <= 0.0:
                self.finish_recording()

        def _make_axes(self, transform: np.ndarray, size: float, width: int) -> list[Any]:
            colors = ((1.0, 0.2, 0.2, 1.0), (0.2, 1.0, 0.35, 1.0), (0.2, 0.55, 1.0, 1.0))
            items = []
            origin = transform[:3, 3]
            for index, color in enumerate(colors):
                endpoint = origin + transform[:3, index] * size
                item = gl.GLLinePlotItem(
                    pos=np.vstack((origin, endpoint)), color=color, width=width
                )
                self.gl_view.addItem(item)
                items.append(item)
            return items

        @staticmethod
        def _update_axes(items: list[Any], transform: np.ndarray, size: float) -> None:
            origin = transform[:3, 3]
            for index, item in enumerate(items):
                item.setData(pos=np.vstack((origin, origin + transform[:3, index] * size)))

        def _demo_image(self) -> np.ndarray:
            image = np.full((720, 1280, 3), (35, 42, 52), dtype=np.uint8)
            self.cv2.putText(
                image, "OFFLINE ROBUST-V2 UI DEMO", (40, 70),
                self.cv2.FONT_HERSHEY_SIMPLEX, 1.35, (220, 220, 220), 3,
            )
            return image

        def _compute_payload(self, frame: np.ndarray) -> dict[str, Any]:
            detections = self.detector.detect(frame)
            height, width = frame.shape[:2]
            target, localization_target, rejection = backend.select_targets(
                detections, width, height, self.args.border_margin_px
            )
            stable_count = self.tracker.update(localization_target)
            depth_snapshot = self.depth.snapshot() if self.depth is not None else None
            waist_snapshot = self.waist_monitor.snapshot() if self.waist_monitor else None
            payload: dict[str, Any] = {
                "timestamp_unix_s": time.time(),
                "target": target,
                "stable": bool(localization_target and stable_count >= self.args.stable_frames),
                "stable_frames": stable_count,
                "localization_eligible": localization_target is not None,
                "localization_rejection_reason": rejection,
                "point_camera_optical_m": None,
                "point_base_pelvis_m": None,
                "point_base_stabilized_uncorrected_m": None,
                "point_base_stabilized_m": None,
                "depth_available": depth_snapshot is not None,
                "depth_error": self.depth.error() if self.depth is not None else "disabled",
                "waist_available": waist_snapshot is not None,
                "extrinsic_status": (
                    "pelvis: URDF initial; base_stabilized: IMU gravity alignment + "
                    "configured Z-only height offset"
                ),
                "stabilized_calibration_translation_m": self.stabilized_calibration[
                    "translation_m"
                ],
                "stabilized_calibration_reference_xyz_m": (
                    self.stabilized_calibration.get("source_measured_xyz_m")
                ),
                "stabilized_calibration_status": self.stabilized_calibration.get(
                    "status", "loaded"
                ),
                "inference_ms": self.detector.last_inference_s * 1000.0,
            }
            pelvis_transform = None
            uncorrected_stabilized_transform = None
            stabilized_transform = None
            if waist_snapshot is not None:
                waist_age = time.monotonic() - waist_snapshot.received_monotonic
                pelvis_transform = backend.pelvis_from_camera_optical(waist_snapshot.q)
                uncorrected_stabilized_transform = backend.stabilized_from_camera_optical(
                    pelvis_transform, waist_snapshot.pelvis_imu_rpy, (0.0, 0.0, 0.0)
                )
                stabilized_transform = backend.stabilized_from_camera_optical(
                    pelvis_transform,
                    waist_snapshot.pelvis_imu_rpy,
                    self.stabilized_calibration["translation_m"],
                )
                payload.update(
                    waist_age_s=waist_age,
                    waist_q_rad=list(waist_snapshot.q),
                    pelvis_imu_rpy_rad=list(waist_snapshot.pelvis_imu_rpy),
                    T_base_camera_optical=pelvis_transform.tolist(),
                    T_base_stabilized_uncorrected_camera_optical=(
                        uncorrected_stabilized_transform.tolist()
                    ),
                    T_base_stabilized_camera_optical=stabilized_transform.tolist(),
                )
            if depth_snapshot is not None:
                payload["depth_age_s"] = time.monotonic() - depth_snapshot.received_monotonic
            if (
                localization_target
                and stable_count >= self.args.stable_frames
                and depth_snapshot is not None
                and pelvis_transform is not None
                and stabilized_transform is not None
                and payload["depth_age_s"] <= self.args.max_depth_age
                and payload["waist_age_s"] <= self.args.max_waist_age
            ):
                estimate = backend.depth_points_in_color_roi(
                    depth_snapshot,
                    backend.camera_roi_from_box(localization_target["bbox_xyxy"]),
                    self.args.max_depth_m,
                )
                if estimate is not None:
                    point_camera = np.asarray(estimate["point_camera_optical_m"] + [1.0])
                    point_pelvis = (pelvis_transform @ point_camera)[:3]
                    point_stabilized_uncorrected = (
                        uncorrected_stabilized_transform @ point_camera
                    )[:3]
                    point_stabilized = (stabilized_transform @ point_camera)[:3]
                    payload.update(estimate)
                    payload["point_base_pelvis_m"] = point_pelvis.tolist()
                    payload["point_base_stabilized_uncorrected_m"] = (
                        point_stabilized_uncorrected.tolist()
                    )
                    payload["point_base_stabilized_m"] = point_stabilized.tolist()
            return payload

        def _annotated(self, frame: np.ndarray, payload: dict[str, Any] | None) -> np.ndarray:
            image = frame.copy()
            if not payload or not payload.get("target"):
                return image
            target = payload["target"]
            x1, y1, x2, y2 = [int(round(value)) for value in target["bbox_xyxy"]]
            u, v = [int(round(value)) for value in target["center_uv"]]
            color = (0, 255, 0) if payload.get("stable") else (0, 200, 255)
            self.cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            self.cv2.drawMarker(image, (u, v), color, self.cv2.MARKER_CROSS, 24, 2)
            self.cv2.putText(
                image, f"foyes_cup {target['confidence']:.3f}",
                (x1, max(24, y1 - 8)), self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
            )
            roi = payload.get("roi_rgb_xyxy")
            if roi:
                rx1, ry1, rx2, ry2 = [int(round(value)) for value in roi]
                self.cv2.rectangle(image, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)
            metric_uv = payload.get("point_color_uv")
            if metric_uv is not None:
                mu, mv = [int(round(value)) for value in metric_uv]
                self.cv2.drawMarker(
                    image,
                    (mu, mv),
                    (0, 255, 255),
                    self.cv2.MARKER_TILTED_CROSS,
                    24,
                    2,
                )
                self.cv2.putText(
                    image,
                    "metric XYZ point",
                    (mu + 8, max(20, mv - 8)),
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    self.cv2.LINE_AA,
                )
            lines = [f"center=({u},{v})  robust-v2"]
            if payload.get("point_camera_optical_m"):
                lines.append("camera XYZ " + "({:+.3f},{:+.3f},{:+.3f})m".format(*payload["point_camera_optical_m"]))
            if payload.get("point_base_pelvis_m"):
                lines.append("pelvis XYZ " + "({:+.3f},{:+.3f},{:+.3f})m".format(*payload["point_base_pelvis_m"]))
            if payload.get("point_base_stabilized_m"):
                uncorrected = payload.get("point_base_stabilized_uncorrected_m")
                if uncorrected:
                    lines.append(
                        "gravity-only XYZ "
                        + "({:+.3f},{:+.3f},{:+.3f})m".format(*uncorrected)
                    )
                lines.append(
                    "Z-adjusted XYZ "
                    + "({:+.3f},{:+.3f},{:+.3f})m".format(
                        *payload["point_base_stabilized_m"]
                    )
                )
            for index, text in enumerate(lines):
                self.cv2.putText(
                    image, text, (20, 35 + index * 30),
                    self.cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                )
            return image

        def _set_rgb(self, image: np.ndarray) -> None:
            image = np.ascontiguousarray(image)
            height, width = image.shape[:2]
            qimage = QtGui.QImage(
                image.data, width, height, int(image.strides[0]), QtGui.QImage.Format_BGR888
            ).copy()
            self.rgb_label.setPixmap(
                QtGui.QPixmap.fromImage(qimage).scaled(
                    self.rgb_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
                )
            )

        def _state_html(self, payload: dict[str, Any] | None) -> str:
            if not payload:
                depth_error = self.depth.error() if self.depth is not None else "waiting"
                return f"<b style='color:#d29922'>WAITING FOR RGB</b><br>{html.escape(str(depth_error))}"
            target = payload.get("target") or {}
            camera_point = payload.get("point_camera_optical_m")
            pelvis_point = payload.get("point_base_pelvis_m")
            uncorrected_point = payload.get("point_base_stabilized_uncorrected_m")
            stabilized_point = payload.get("point_base_stabilized_m")

            def vector(value: Any) -> str:
                return "unavailable" if value is None else "({:+.4f}, {:+.4f}, {:+.4f}) m".format(*value)

            if stabilized_point is not None:
                state, color = "RGB + ROBUST YOLO + METRIC DEPTH / 3D READY", "#7ee787"
            elif target:
                state, color = "CUP DETECTED / WAITING FOR STABLE METRIC 3D", "#d29922"
            else:
                state, color = "RGB READY / CUP NOT DETECTED", "#d29922"
            waist = payload.get("waist_q_rad")
            waist_text = "unavailable" if waist is None else "yaw {:+.2f}° · roll {:+.2f}° · pitch {:+.2f}°".format(*[math.degrees(v) for v in waist])
            imu = payload.get("pelvis_imu_rpy_rad")
            imu_text = "unavailable" if imu is None else "roll {:+.2f}° · pitch {:+.2f}° · yaw {:+.2f}°".format(*[math.degrees(v) for v in imu])
            depth_text = (
                f"connected · age {payload.get('depth_age_s', 0):.3f}s"
                if payload.get("depth_available")
                else "waiting: " + html.escape(str(payload.get("depth_error") or "not connected"))
            )
            correction = payload.get("stabilized_calibration_translation_m")
            reference = payload.get("stabilized_calibration_reference_xyz_m")
            return (
                f"<b style='color:{color}'>{state}</b> · stable frames {payload.get('stable_frames', 0)}<br>"
                f"confidence <b>{target.get('confidence', 0.0):.3f}</b> · center_uv {target.get('center_uv')}<br><br>"
                f"<span style='color:#00d9ff'><b>cup @ camera_color_optical</b></span> "
                f"(X right, Y down, Z forward)<br>{vector(camera_point)}<br><br>"
                f"<span style='color:#ffc400'><b>cup @ pelvis/base_link</b></span> "
                f"(body-fixed: X forward, Y left, Z body-up)<br>{vector(pelvis_point)}<br><br>"
                f"<span style='color:#50ff8c'><b>cup @ base_stabilized</b></span> "
                f"gravity-only, X/Y unfitted<br>{vector(uncorrected_point)}<br>"
                f"after configured Z-only height correction<br>{vector(stabilized_point)}<br>"
                f"correction ΔXYZ {vector(correction)} · "
                f"manual reference (not fitted) {vector(reference)}<br><br>"
                f"waist: {waist_text}<br>pelvis IMU: {imu_text}<br>"
                f"metric depth: {depth_text}<br>"
                f"depth inliers {payload.get('inlier_samples', 0)} / {payload.get('projected_samples', 0)} · "
                f"inference {payload.get('inference_ms', 0):.1f} ms<br>"
                f"<span style='color:#ff9f43'>{html.escape(str(payload.get('localization_rejection_reason') or ''))}</span><br>"
                f"<span style='color:#d29922'>{html.escape(str(payload.get('extrinsic_status', '')))}</span><br>"
                f"<span style='color:#ff7b72'>{html.escape(str(payload.get('stabilized_calibration_status', '')))}</span>"
            )

        def _update_scene(self, payload: dict[str, Any] | None) -> None:
            transform_value = (
                payload.get("T_base_stabilized_camera_optical")
                or payload.get("T_base_camera_optical")
                if payload
                else None
            )
            if transform_value is None:
                self.camera_point.setData(pos=np.empty((0, 3)))
                self.cup_point.setData(pos=np.empty((0, 3)))
                self.ray.setData(pos=np.empty((0, 3)))
                self.top_line.setData([], [])
                self.top_points.setData([], [])
                return
            transform = np.asarray(transform_value, dtype=float)
            origin = transform[:3, 3]
            self._update_axes(self.camera_axes, transform, 0.14)
            self.camera_point.setData(pos=origin.reshape(1, 3))
            cup_value = payload.get("point_base_stabilized_m") or payload.get(
                "point_base_pelvis_m"
            )
            if cup_value is None:
                self.cup_point.setData(pos=np.empty((0, 3)))
                self.ray.setData(pos=np.empty((0, 3)))
                self.top_line.setData([], [])
                self.top_points.setData([0.0, origin[1]], [0.0, origin[0]])
                return
            cup = np.asarray(cup_value, dtype=float)
            self.cup_point.setData(pos=cup.reshape(1, 3))
            self.ray.setData(pos=np.vstack((origin, cup)))
            self.top_line.setData([origin[1], cup[1]], [origin[0], cup[0]])
            self.top_points.setData(
                [0.0, origin[1], cup[1]], [0.0, origin[0], cup[0]],
                brush=[pg.mkBrush("white"), pg.mkBrush("#00d9ff"), pg.mkBrush("#ffc400")],
                symbol=["s", "t", "o"],
            )

        def refresh(self) -> None:
            if self.args.demo:
                frame = self._demo_image()
            else:
                assert self.rgb is not None
                self.rgb.poll_bus(self.Gst)
                self.rgb.pull(self.Gst, np)
                frame = self.rgb.frame
                now = time.monotonic()
                if (
                    frame is not None
                    and self.rgb.frames != self.last_rgb_count
                    and now - self.last_inference >= 1.0 / self.args.inference_hz
                ):
                    try:
                        self.payload = self._compute_payload(frame)
                    except Exception as exc:
                        self.status.setText(f"localization error: {exc}")
                    self.last_rgb_count = self.rgb.frames
                    self.last_inference = now
            if frame is not None:
                self._set_rgb(self._annotated(frame, self.payload))
            self._update_scene(self.payload)
            self.update_recording(self.payload)
            self.state_label.setText(self._state_html(self.payload))
            if self.args.demo:
                self.status.setText("offline demo · robust-v2 · no network or DDS")
            elif self.rgb is not None:
                self.status.setText(
                    f"RGB {self.rgb.fps():.1f} fps · robust-v2 · passive read-only"
                )

        def shutdown(self) -> None:
            if self.shutdown_done:
                return
            self.shutdown_done = True
            self.timer.stop()
            if self.rgb is not None:
                self.rgb.stop(self.Gst, preserve_error=True)
            if self.depth is not None:
                self.depth.stop()

        def closeEvent(self, event: Any) -> None:  # noqa: N802
            self.shutdown()
            event.accept()

    return Window


def validate(args: argparse.Namespace) -> int:
    model = args.model.expanduser().resolve()
    if not model.is_file():
        raise RuntimeError(f"model not found: {model}")
    stabilized_calibration = backend.load_stabilized_calibration(
        args.stabilized_calibration
    )
    cv2, np_module, Gst = camera._load_dependencies()
    Gst.init(None)
    camera._require_gstreamer_elements(
        Gst, ("udpsrc", "queue", "rtph264depay", "avdec_h264", "videoconvert", "appsink")
    )
    camera._validate_interface(args.iface)
    detector = backend.FoyesCupOnnxDetector(
        cv2, str(model), candidate_confidence=args.candidate_confidence,
        confirm_confidence=args.confirm_confidence,
    )
    output = detector.detect(np_module.zeros((720, 1280, 3), dtype=np_module.uint8))
    import pyqtgraph  # noqa: F401
    import pyqtgraph.opengl  # noqa: F401

    print(f"Validated robust model: {model}")
    print(
        f"Validated configured stabilized calibration: "
        f"{args.stabilized_calibration} translation={stabilized_calibration['translation_m']}"
    )
    print(f"Validated ONNX output; detections on blank frame: {len(output)}")
    print(f"Validated OpenCV {cv2.__version__}, NumPy {np_module.__version__}, Qt/OpenGL/GStreamer")
    print("No camera, depth socket, DDS, LiDAR, or robot-command stream was opened.")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if not 1 <= args.rgb_port <= 65535 or not 1 <= args.depth_port <= 65535:
        raise SystemExit("ports must be between 1 and 65535")
    if not 0.05 <= args.candidate_confidence <= args.confirm_confidence <= 0.99:
        raise SystemExit("invalid candidate/confirmation confidence")
    if min(args.inference_hz, args.stable_frames, args.max_depth_age, args.max_waist_age, args.max_depth_m) <= 0:
        raise SystemExit("rates, ages, stable frames, and depth range must be positive")
    if args.auto_record_seconds < 0 or 0 < args.auto_record_seconds < 2:
        raise SystemExit("--auto-record-seconds must be 0 or at least 2")
    try:
        if args.validate_only:
            return validate(args)
        cv2, _np_module, Gst = camera._load_dependencies()
        Gst.init(None)
        waist_monitor = None
        waist_subscriber = None
        if not args.demo:
            camera._require_gstreamer_elements(
                Gst, ("udpsrc", "queue", "rtph264depay", "avdec_h264", "videoconvert", "appsink")
            )
            camera._validate_interface(args.iface)
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

            waist_monitor = backend.WaistMonitor()
            ChannelFactoryInitialize(0, args.iface)
            waist_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
            waist_subscriber.Init(waist_monitor.handle, 10)

        from PyQt5 import QtCore, QtGui, QtWidgets
        import pyqtgraph as pg
        import pyqtgraph.opengl as gl

        restore_qt_plugin_path(QtCore)
        app = QtWidgets.QApplication(sys.argv)
        Window = create_window_class(QtCore, QtGui, QtWidgets, pg, gl)
        window = Window(args, cv2, Gst, waist_monitor, waist_subscriber)
        app.aboutToQuit.connect(window.shutdown)
        signal.signal(signal.SIGINT, lambda *_: app.quit())
        window.show()
        if args.auto_close_seconds > 0:
            QtCore.QTimer.singleShot(int(args.auto_close_seconds * 1000), app.quit)
        return int(app.exec())
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
