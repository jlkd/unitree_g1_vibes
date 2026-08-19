#!/usr/bin/env python3
"""Combined G1 sensor dashboard with optional, explicitly gated locomotion.

Default mode is passive and shows:
* Unitree stock RGB multicast
* D435i colorized depth
* D435i infrared-left and infrared-right
* D435i accelerometer/gyroscope telemetry
* MID-360 KISS-ICP 3-D map and 2-D occupancy preview

``--enable-drive`` adds only sport-mode velocity control for an already-ready
FSM-501 robot.  It never boots the robot, initializes arms/hands, calls Damp,
or calls ZeroTorque.  A second typed confirmation is required at runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

# Import first: this selects the validated PyQt5 backend before pyqtgraph is
# loaded and exposes the already-tested LiDAR map widgets/worker.
import lidar_map_viewer as lidar
import rgb_depth_viewer as camera
from pyqtgraph.Qt import QtGui


QtCore = lidar.QtCore
QtWidgets = lidar.QtWidgets


DEFAULT_IFACE = "eno2"
DEFAULT_RGB_GROUP = "230.1.1.1"
DEFAULT_RGB_PORT = 1720
DEFAULT_DEPTH_PORT = 5602
DEFAULT_IR_PORT = 5603
DEFAULT_IMU_PORT = 5605


def _restore_pyqt_plugin_path() -> None:
    """Undo cv2 wheel's process-wide Qt plugin path override."""

    plugins = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(plugins, "platforms")
    current = os.environ.get("QT_PLUGIN_PATH", "")
    if "site-packages/cv2" in current:
        os.environ.pop("QT_PLUGIN_PATH", None)


def _rtp_description(port: int, payload: int) -> str:
    return (
        f"udpsrc port={port} "
        'caps="application/x-rtp,media=video,encoding-name=H264,'
        f'payload={payload},clock-rate=90000" ! '
        "rtph264depay ! avdec_h264 ! videoconvert ! "
        "queue max-size-buffers=2 leaky=downstream ! "
        "video/x-raw,format=BGR ! "
        "appsink name=sink emit-signals=false sync=false drop=true max-buffers=1"
    )


class ImuReceiver:
    def __init__(self, port: int) -> None:
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(("0.0.0.0", port))
        self.socket.setblocking(False)
        self.latest: dict[str, Any] | None = None
        self.received_at = 0.0
        self.error: str | None = None

    def poll(self) -> None:
        while True:
            try:
                payload, _address = self.socket.recvfrom(65535)
            except BlockingIOError:
                return
            except OSError as exc:
                self.error = str(exc)
                return
            try:
                message = json.loads(payload.decode("utf-8"))
                if message.get("schema") != "g1-realsense-imu-v1":
                    raise ValueError("unexpected telemetry schema")
                self.latest = message
                self.received_at = time.monotonic()
                self.error = None
            except Exception as exc:
                self.error = f"invalid IMU datagram: {exc}"

    def text(self) -> str:
        if self.latest is None:
            return "D435i IMU\nWaiting for UDP telemetry..." if not self.error else self.error
        age = time.monotonic() - self.received_at
        accel = self.latest.get("accel_m_s2")
        gyro = self.latest.get("gyro_rad_s")

        def vector(value: Any, unit: str) -> str:
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                return "unavailable"
            return f"x {value[0]:+7.3f}  y {value[1]:+7.3f}  z {value[2]:+7.3f} {unit}"

        return "\n".join(
            (
                f"D435i IMU — age {age:.2f}s",
                "Accel: " + vector(accel, "m/s²"),
                "Gyro:  " + vector(gyro, "rad/s"),
                f"Roll estimate:  {self.latest.get('roll_deg_estimate', 0.0):+7.2f}°",
                f"Pitch estimate: {self.latest.get('pitch_deg_estimate', 0.0):+7.2f}°",
                f"Video timestamp: {self.latest.get('video_timestamp_ms')}",
            )
        )

    def close(self) -> None:
        try:
            self.socket.close()
        except Exception:
            pass


class DashboardWindow(QtWidgets.QMainWindow):
    def __init__(self, args, cv2: Any, np: Any, Gst: Any, drive: Any = None) -> None:
        super().__init__()
        self.args = args
        self.cv2 = cv2
        self.np = np
        self.Gst = Gst
        self.drive = drive
        self.stop_event = threading.Event()
        self.lidar_thread: threading.Thread | None = None
        self.shutdown_done = False
        self.pressed: set[int] = set()
        self.drive_error: str | None = None
        self.current_velocity = (0.0, 0.0, 0.0)

        self.setWindowTitle(
            "G1 Sensor Dashboard" + (" — DRIVE ENABLED" if drive is not None else " — PASSIVE")
        )
        self.resize(1900, 1000)

        # ---------------- camera receivers ----------------
        self.rgb = camera.StreamState(
            "RGB — Unitree video_hub_pc4",
            camera._rgb_description(args.iface, args.rgb_group, args.rgb_port),
        )
        self.depth = camera.StreamState(
            "Depth — colorized visualization",
            _rtp_description(args.depth_port, 97),
        )
        self.ir = camera.StreamState(
            "Stereo infrared",
            _rtp_description(args.ir_port, 98),
        )
        self.streams = [self.rgb, self.depth, self.ir]
        for stream in self.streams:
            stream.start(Gst)
        self.imu = ImuReceiver(args.imu_port)

        # ---------------- left sensor panel ----------------
        sensor_panel = QtWidgets.QWidget()
        sensor_layout = QtWidgets.QGridLayout(sensor_panel)
        self.rgb_label = self._video_label("RGB — waiting")
        self.depth_label = self._video_label("Depth — waiting")
        self.ir_left_label = self._video_label("Infrared left — waiting")
        self.ir_right_label = self._video_label("Infrared right — waiting")
        sensor_layout.addWidget(self.rgb_label, 0, 0)
        sensor_layout.addWidget(self.depth_label, 0, 1)
        sensor_layout.addWidget(self.ir_left_label, 1, 0)
        sensor_layout.addWidget(self.ir_right_label, 1, 1)

        self.imu_label = QtWidgets.QLabel("D435i IMU — waiting")
        self.imu_label.setMinimumHeight(135)
        self.imu_label.setStyleSheet(
            "background:#181818;color:#dddddd;padding:10px;font-family:monospace"
        )
        self.imu_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        sensor_layout.addWidget(self.imu_label, 2, 0, 1, 2)

        controls = (
            "PASSIVE VIEW — no robot commands"
            if drive is None
            else "DRIVE: W/S forward · A/D turn · Q/E lateral · Shift turbo · Space stop · Z/Esc exit"
        )
        self.control_label = QtWidgets.QLabel(controls)
        self.control_label.setStyleSheet(
            "background:#252525;color:#7ee787;padding:8px;font-weight:bold"
        )
        sensor_layout.addWidget(self.control_label, 3, 0, 1, 2)

        # ---------------- embedded proven LiDAR panels ----------------
        if not args.no_lidar:
            self.lidar_shared = lidar.SharedMap()
            lidar_args = SimpleNamespace(
                clearance_m=args.clearance_m,
                max_ui_points=args.max_ui_points,
            )
            self.lidar_shell = lidar.MapWindow(self.lidar_shared, self.stop_event, lidar_args)
            self.lidar_widget = self.lidar_shell.takeCentralWidget()
            worker_args = SimpleNamespace(
                preset=args.preset,
                mount=args.mount,
                tilt_deg=args.tilt_deg,
                tilt_axis=args.tilt_axis,
            )
            self.lidar_thread = threading.Thread(
                target=lidar._slam_worker,
                args=(self.lidar_shared, self.stop_event, worker_args),
                daemon=True,
                name="mid360-slam",
            )
            self.lidar_thread.start()
        else:
            self.lidar_shared = None
            self.lidar_shell = None
            self.lidar_widget = QtWidgets.QLabel("LiDAR disabled (--no-lidar)")
            self.lidar_widget.setAlignment(QtCore.Qt.AlignCenter)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(sensor_panel)
        splitter.addWidget(self.lidar_widget)
        splitter.setSizes([760, 1140])
        self.setCentralWidget(splitter)

        self.status = QtWidgets.QLabel("Starting streams")
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(
            QtWidgets.QLabel("PyQt5 · viewer-only" if drive is None else "PyQt5 · FSM-501 velocity only")
        )

        self.refresh_timer = QtCore.QTimer(self)
        self.refresh_timer.setInterval(33)
        self.refresh_timer.timeout.connect(self.refresh)
        self.refresh_timer.start()

        self.drive_timer = QtCore.QTimer(self)
        self.drive_timer.setInterval(50)
        self.drive_timer.timeout.connect(self.send_drive_command)
        if drive is not None:
            self.drive_timer.start()

        QtWidgets.QApplication.instance().installEventFilter(self)

    @staticmethod
    def _video_label(text: str):
        label = QtWidgets.QLabel(text)
        label.setMinimumSize(340, 255)
        label.setAlignment(QtCore.Qt.AlignCenter)
        label.setStyleSheet("background:black;color:#bbbbbb")
        return label

    def _set_image(self, label: Any, image: Any) -> None:
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            return
        image = self.np.ascontiguousarray(image)
        height, width = image.shape[:2]
        qimage = QtGui.QImage(
            image.data, width, height, int(image.strides[0]), QtGui.QImage.Format_BGR888
        ).copy()
        pixmap = QtGui.QPixmap.fromImage(qimage).scaled(
            label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        label.setPixmap(pixmap)

    def refresh(self) -> None:
        for stream in self.streams:
            stream.poll_bus(self.Gst)
            stream.pull(self.Gst, self.np)
        self.imu.poll()

        self._set_image(
            self.rgb_label,
            camera._display_frame(self.rgb, self.cv2, self.np, 640, 480),
        )
        self._set_image(
            self.depth_label,
            camera._display_frame(self.depth, self.cv2, self.np, 640, 480),
        )

        if self.ir.frame is None:
            waiting = camera._display_frame(self.ir, self.cv2, self.np, 640, 480)
            self._set_image(self.ir_left_label, waiting)
            self._set_image(self.ir_right_label, waiting)
        else:
            frame = self.ir.frame
            midpoint = frame.shape[1] // 2
            self._set_image(self.ir_left_label, frame[:, :midpoint])
            self._set_image(self.ir_right_label, frame[:, midpoint:])

        self.imu_label.setText(self.imu.text())
        lidar_text = "LiDAR disabled"
        if self.lidar_shared is not None:
            _latest, count, lidar_status, lidar_error = self.lidar_shared.snapshot()
            lidar_text = lidar_error or f"{lidar_status}; map frames {count}"
        drive_text = "passive"
        if self.drive is not None:
            drive_text = (
                "disabled: " + self.drive_error
                if self.drive_error
                else "vx={:+.2f} vy={:+.2f} ω={:+.2f}".format(*self.current_velocity)
            )
        self.status.setText(
            f"RGB {self.rgb.fps():.1f} fps · Depth {self.depth.fps():.1f} fps · "
            f"IR {self.ir.fps():.1f} fps · {lidar_text} · {drive_text}"
        )

    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802 (Qt API)
        if self.drive is None:
            return super().eventFilter(watched, event)
        event_type = event.type()
        if event_type == QtCore.QEvent.ApplicationDeactivate:
            self.pressed.clear()
            self._immediate_stop()
            return False
        if event_type not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            return super().eventFilter(watched, event)
        if event.isAutoRepeat():
            return True
        key = int(event.key())
        if event_type == QtCore.QEvent.KeyPress:
            self.pressed.add(key)
            if key in (QtCore.Qt.Key_Escape, QtCore.Qt.Key_Z):
                self._immediate_stop()
                self.close()
                return True
            if key == QtCore.Qt.Key_Space:
                self._immediate_stop()
                return True
        else:
            self.pressed.discard(key)
        return key in {
            QtCore.Qt.Key_W, QtCore.Qt.Key_S, QtCore.Qt.Key_A, QtCore.Qt.Key_D,
            QtCore.Qt.Key_Q, QtCore.Qt.Key_E, QtCore.Qt.Key_Space,
            QtCore.Qt.Key_Shift, QtCore.Qt.Key_Escape, QtCore.Qt.Key_Z,
        }

    def _velocity_from_keys(self) -> tuple[float, float, float]:
        if QtCore.Qt.Key_Space in self.pressed:
            return 0.0, 0.0, 0.0
        turbo = self.args.turbo if QtCore.Qt.Key_Shift in self.pressed else 1.0

        def axis(positive: int, negative: int, magnitude: float) -> float:
            plus = positive in self.pressed
            minus = negative in self.pressed
            return (magnitude if plus and not minus else -magnitude if minus and not plus else 0.0) * turbo

        return (
            axis(QtCore.Qt.Key_W, QtCore.Qt.Key_S, self.args.drive_linear),
            axis(QtCore.Qt.Key_Q, QtCore.Qt.Key_E, self.args.drive_lateral),
            axis(QtCore.Qt.Key_A, QtCore.Qt.Key_D, self.args.drive_angular),
        )

    def send_drive_command(self) -> None:
        if self.drive is None or self.drive_error:
            return
        velocity = self._velocity_from_keys()
        try:
            self.drive.send(*velocity)
            self.current_velocity = velocity
        except Exception as exc:
            self.drive_error = str(exc)
            self.pressed.clear()
            self.drive_timer.stop()
            self._immediate_stop()

    def _immediate_stop(self) -> None:
        self.current_velocity = (0.0, 0.0, 0.0)
        if self.drive is not None:
            try:
                self.drive.stop(repeat=3)
            except Exception:
                pass

    def shutdown(self) -> None:
        if self.shutdown_done:
            return
        self.shutdown_done = True
        self.stop_event.set()
        self.refresh_timer.stop()
        self.drive_timer.stop()
        self.pressed.clear()
        self._immediate_stop()
        for stream in self.streams:
            stream.stop(self.Gst, preserve_error=True)
        self.imu.close()
        if self.lidar_shell is not None:
            self.lidar_shell.timer.stop()
        if self.drive is not None:
            self.drive.close()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        self.shutdown()
        event.accept()


def _build_streams(args, Gst: Any) -> list[camera.StreamState]:
    return [
        camera.StreamState("RGB", camera._rgb_description(args.iface, args.rgb_group, args.rgb_port)),
        camera.StreamState("Depth", _rtp_description(args.depth_port, 97)),
        camera.StreamState("Stereo IR", _rtp_description(args.ir_port, 98)),
    ]


def _validate(args) -> int:
    _cv2, _np, Gst = camera._load_dependencies()
    Gst.init(None)
    camera._require_gstreamer_elements(
        Gst,
        ("udpsrc", "queue", "rtph264depay", "avdec_h264", "videoconvert", "appsink"),
    )
    camera._validate_interface(args.iface)
    for stream in _build_streams(args, Gst):
        pipeline = Gst.parse_launch(stream.description)
        if pipeline.get_by_name("sink") is None:
            raise RuntimeError(f"{stream.label}: appsink not created")
        pipeline.set_state(Gst.State.NULL)
        print(f"Validated camera pipeline: {stream.label}")
    sdk_lib = lidar.REPO_DIR / "livox-SDK2" / "build" / "sdk_core" / "liblivox_lidar_sdk_shared.so"
    if not sdk_lib.exists():
        raise RuntimeError(f"Livox SDK library missing: {sdk_lib}")
    print(f"Validated LiDAR SDK: {sdk_lib}")
    print(f"Validated Qt backend: {lidar.QT_LIB}")
    print("No camera/LiDAR network streams or robot-control interfaces were opened.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="G1 RGB/depth/IR/IMU/LiDAR dashboard with optional gated locomotion",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--rgb-group", default=DEFAULT_RGB_GROUP)
    parser.add_argument("--rgb-port", type=int, default=DEFAULT_RGB_PORT)
    parser.add_argument("--depth-port", type=int, default=DEFAULT_DEPTH_PORT)
    parser.add_argument("--ir-port", type=int, default=DEFAULT_IR_PORT)
    parser.add_argument("--imu-port", type=int, default=DEFAULT_IMU_PORT)
    parser.add_argument("--no-lidar", action="store_true")
    parser.add_argument("--preset", choices=("indoor", "outdoor"), default="indoor")
    parser.add_argument("--mount", choices=("normal", "upside_down"), default="upside_down")
    parser.add_argument("--tilt-deg", type=float, default=0.0)
    parser.add_argument("--tilt-axis", choices=("x", "y", "z"), default="y")
    parser.add_argument("--clearance-m", type=float, default=0.20)
    parser.add_argument("--max-ui-points", type=int, default=200_000)
    parser.add_argument("--enable-drive", action="store_true")
    parser.add_argument("--drive-linear", type=float, default=0.20)
    parser.add_argument("--drive-lateral", type=float, default=0.08)
    parser.add_argument("--drive-angular", type=float, default=0.18)
    parser.add_argument("--turbo", type=float, default=1.5)
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    ports = (args.rgb_port, args.depth_port, args.ir_port, args.imu_port)
    if any(not 1 <= port <= 65535 for port in ports):
        raise SystemExit("all ports must be between 1 and 65535")
    if len(set(ports)) != len(ports):
        raise SystemExit("RGB, depth, IR, and IMU ports must be distinct")
    if args.clearance_m < 0 or args.max_ui_points < 1:
        raise SystemExit("clearance must be non-negative and max-ui-points positive")
    if min(args.drive_linear, args.drive_lateral, args.drive_angular) <= 0 or args.turbo < 1.0:
        raise SystemExit("drive speeds must be positive and turbo must be at least 1.0")

    try:
        if args.validate_only:
            return _validate(args)

        drive = None
        if args.enable_drive:
            confirmation = input(
                "Robot must already be supported, feet loaded, in FSM 501, with a clear area. "
                "Type DRIVE to enable dashboard locomotion: "
            )
            if confirmation != "DRIVE":
                raise SystemExit("Cancelled; no robot-control interface was opened")
            from dashboard_drive import DashboardDrive

            drive = DashboardDrive(args.iface)
            fsm_id, fsm_mode = drive.initialize()
            print(f"Dashboard drive enabled: FSM {fsm_id}, mode {fsm_mode}")

        cv2, np, Gst = camera._load_dependencies()
        Gst.init(None)
        camera._require_gstreamer_elements(
            Gst,
            ("udpsrc", "queue", "rtph264depay", "avdec_h264", "videoconvert", "appsink"),
        )
        camera._validate_interface(args.iface)

        _restore_pyqt_plugin_path()
        app = QtWidgets.QApplication(sys.argv)
        window = DashboardWindow(args, cv2, np, Gst, drive=drive)
        signal.signal(signal.SIGINT, lambda *_: app.quit())
        app.aboutToQuit.connect(window.shutdown)
        window.show()
        rc = app.exec()
        window.shutdown()
        if window.lidar_thread is not None:
            window.lidar_thread.join(timeout=3.0)
        return int(rc)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
