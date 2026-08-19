#!/usr/bin/env python3
"""Passive MID-360 SLAM map viewer using Qt5/pyqtgraph.

This is the sensor-only counterpart to the map pane in ``run_geoff_gui.py``.
It talks only to the Livox MID-360 and deliberately imports no Unitree SDK,
DDS, locomotion, arm, hand, keyboard-control, RGB, or depth-camera modules.

The Livox SDK places the sensor in Normal mode and enables point delivery.
It never sends a command to the G1 motion computers.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
from typing import Optional

# PySide6 currently cannot load its xcb plugin on this laptop because the
# optional libxcb-cursor runtime is absent.  PyQt5 is already installed and
# its Qt/OpenGL stack has been validated, so make pyqtgraph select it before
# importing any Qt module.
os.environ["PYQTGRAPH_QT_LIB"] = "PyQt5"

# live_slam is patched below to use a Qt sink, so Open3D is not needed.  Keep
# CUDA hidden as a further guard in case another dependency imports Open3D.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QT_LIB, QtCore, QtWidgets


REPO_DIR = Path(__file__).resolve().parent
DEFAULT_HOST_IP = "192.168.123.222"


def _iface_ipv4(iface: str) -> Optional[str]:
    """Return an interface's IPv4 address without shelling out."""

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        request = struct.pack("256s", iface[:15].encode("ascii"))
        response = fcntl.ioctl(sock.fileno(), 0x8915, request)  # SIOCGIFADDR
        return socket.inet_ntoa(response[20:24])
    except OSError:
        return None
    finally:
        sock.close()


class SharedMap:
    """Latest-only handoff between the Livox callback and Qt thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest: tuple[np.ndarray, Optional[np.ndarray]] | None = None
        self.frame_count = 0
        self.status = "Waiting for MID-360"
        self.error: str | None = None

    def publish(self, xyz: np.ndarray, pose: Optional[np.ndarray]) -> None:
        # KISS-ICP may reuse its map storage.  Own a stable snapshot before
        # handing it to another thread.
        xyz_copy = np.asarray(xyz, dtype=np.float32).copy()
        pose_copy = None if pose is None else np.asarray(pose, dtype=np.float64).copy()
        with self.lock:
            self.latest = (xyz_copy, pose_copy)
            self.frame_count += 1
            self.status = "Receiving SLAM map"

    def set_status(self, message: str) -> None:
        with self.lock:
            self.status = message

    def set_error(self, message: str) -> None:
        with self.lock:
            self.error = message
            self.status = "LiDAR worker stopped"

    def snapshot(self):
        with self.lock:
            return self.latest, self.frame_count, self.status, self.error


class QtSlamSink:
    """Drop-in replacement for ``live_slam._Viewer``."""

    shared: SharedMap | None = None

    def __init__(self) -> None:
        if self.shared is None:
            raise RuntimeError("QtSlamSink.shared was not configured")

    def push(self, xyz: np.ndarray, pose: Optional[np.ndarray]) -> None:
        assert self.shared is not None
        self.shared.publish(xyz, pose)

    def tick(self) -> bool:
        return True

    def close(self) -> None:
        pass


def _slam_worker(shared: SharedMap, stop: threading.Event, args) -> None:
    """Own the Livox SDK and KISS-ICP pipeline."""

    demo = None
    try:
        os.environ["LIVOX_PRESET"] = args.preset
        os.environ["LIVOX_MOUNT"] = args.mount
        os.environ["LIDAR_TILT_DEG"] = str(args.tilt_deg)
        os.environ["LIDAR_TILT_AXIS"] = args.tilt_axis

        # Make the repo's SDK library available without sudo make install or
        # a persistent linker configuration change.
        sdk_lib = REPO_DIR / "livox-SDK2" / "build" / "sdk_core" / "liblivox_lidar_sdk_shared.so"
        if not sdk_lib.exists():
            raise FileNotFoundError(f"Livox SDK library not found: {sdk_lib}")
        ctypes.CDLL(str(sdk_lib), mode=ctypes.RTLD_GLOBAL)

        # Import only after setting all configuration environment variables.
        import live_slam

        QtSlamSink.shared = shared
        live_slam._Viewer = QtSlamSink

        shared.set_status("Starting Livox SDK and KISS-ICP")
        demo = live_slam.LiveSLAMDemo()
        shared.set_status("MID-360 connected; waiting for map frames")

        # Livox SDK2 delivers data on its own native threads.  This worker only
        # remains alive to coordinate deterministic shutdown.
        while not stop.wait(0.1):
            pass
    except BaseException as exc:  # keep native/worker errors visible in GUI
        shared.set_error(f"{type(exc).__name__}: {exc}")
    finally:
        if demo is not None:
            try:
                demo.shutdown()
            except Exception as exc:
                shared.set_error(f"Shutdown error: {exc}")


class MapWindow(QtWidgets.QMainWindow):
    def __init__(self, shared: SharedMap, stop: threading.Event, args) -> None:
        super().__init__()
        self.shared = shared
        self.stop = stop
        self.clearance_m = args.clearance_m
        self.max_ui_points = args.max_ui_points
        self.last_frame = -1
        self.ground_z: float | None = None
        self.pose_items: list[gl.GLLinePlotItem] = []

        self.setWindowTitle("G1 MID-360 — Passive SLAM Map")
        self.resize(1500, 850)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.setCentralWidget(splitter)

        # Interactive bird's-eye occupancy view.
        self.map_widget = pg.GraphicsLayoutWidget()
        self.map_box = self.map_widget.addViewBox(lockAspect=True, enableMouse=True)
        self.map_box.setMenuEnabled(False)
        self.map_box.invertY(True)
        self.map_image = pg.ImageItem()
        self.map_box.addItem(self.map_image)
        splitter.addWidget(self.map_widget)

        # Interactive 3-D map, using the same widget family as Geoff GUI.
        self.gl_view = gl.GLViewWidget()
        self.gl_view.setCameraPosition(distance=20, elevation=25, azimuth=45)
        self.scatter = gl.GLScatterPlotItem(size=1.5, pxMode=True)
        self.gl_view.addItem(self.scatter)

        grid = gl.GLGridItem()
        grid.setSize(20, 20)
        grid.setSpacing(1, 1)
        self.gl_view.addItem(grid)
        splitter.addWidget(self.gl_view)
        splitter.setSizes([500, 1000])

        self.status_label = QtWidgets.QLabel("Starting")
        self.statusBar().addWidget(self.status_label, 1)
        self.backend_label = QtWidgets.QLabel(f"Qt: {QT_LIB}   sensor-only")
        self.statusBar().addPermanentWidget(self.backend_label)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()

    def refresh(self) -> None:
        latest, frame_count, status, error = self.shared.snapshot()
        if error:
            self.status_label.setText(f"ERROR — {error}")
            self.status_label.setStyleSheet("color: #ff6666")
        else:
            self.status_label.setText(status)

        if latest is None or frame_count == self.last_frame:
            return
        self.last_frame = frame_count

        xyz, pose = latest
        if xyz.size == 0:
            return
        if xyz.shape[0] > self.max_ui_points:
            step = xyz.shape[0] // self.max_ui_points + 1
            xyz_ui = xyz[::step]
        else:
            xyz_ui = xyz

        colors = self._height_colors(xyz_ui)
        self.scatter.setData(pos=xyz_ui, color=colors, size=1.5, pxMode=True)
        self._update_pose(pose, xyz_ui)
        self._update_occupancy(xyz_ui, pose)
        self.status_label.setText(
            f"{status} — frame {frame_count:,}, map {xyz.shape[0]:,} points, "
            f"display {xyz_ui.shape[0]:,}"
        )

    @staticmethod
    def _height_colors(xyz: np.ndarray) -> np.ndarray:
        z = xyz[:, 2]
        lo, hi = np.percentile(z, (2.0, 98.0))
        span = max(float(hi - lo), 0.25)
        values = np.clip((z - lo) / span, 0.0, 1.0) ** 0.45
        try:
            return pg.colormap.get("turbo").map(values, mode="float").astype(np.float32)
        except Exception:
            return np.column_stack((values, 1.0 - values, np.ones_like(values), np.ones_like(values))).astype(
                np.float32
            )

    def _update_pose(self, pose: Optional[np.ndarray], xyz: np.ndarray) -> None:
        for item in self.pose_items:
            self.gl_view.removeItem(item)
        self.pose_items.clear()
        if pose is None or pose.shape != (4, 4):
            return

        origin = pose[:3, 3]
        size = float(np.clip(np.linalg.norm(np.ptp(xyz, axis=0)) * 0.03, 0.25, 1.5))
        specs = (
            (np.array([size, 0.0, 0.0]), (1.0, 0.0, 0.0, 1.0)),
            (np.array([0.0, size, 0.0]), (0.0, 1.0, 0.0, 1.0)),
            (np.array([0.0, 0.0, size]), (0.0, 0.4, 1.0, 1.0)),
        )
        for local_axis, color in specs:
            endpoint = origin + pose[:3, :3] @ local_axis
            item = gl.GLLinePlotItem(
                pos=np.vstack((origin, endpoint)), color=color, width=3, antialias=True
            )
            self.gl_view.addItem(item)
            self.pose_items.append(item)

    def _update_occupancy(self, xyz: np.ndarray, pose: Optional[np.ndarray]) -> None:
        if xyz.shape[0] == 0:
            return

        instant_ground = float(np.percentile(xyz[:, 2], 5.0))
        if self.ground_z is None:
            self.ground_z = instant_ground
        else:
            self.ground_z = 0.95 * self.ground_z + 0.05 * instant_ground

        obstacles = xyz[xyz[:, 2] > self.ground_z + self.clearance_m]
        xy_source = xyz[:, :2]
        low = np.percentile(xy_source, 1.0, axis=0)
        high = np.percentile(xy_source, 99.0, axis=0)
        if pose is not None and pose.shape == (4, 4):
            low = np.minimum(low, pose[:2, 3] - 1.0)
            high = np.maximum(high, pose[:2, 3] + 1.0)

        span = max(float(np.max(high - low)), 1.0)
        margin = 8
        scale = (480 - 2 * margin) / span
        canvas = np.full((480, 480, 3), 25, dtype=np.uint8)

        def to_pixel(points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            px = ((points_xy[:, 1] - low[1]) * scale + margin).astype(np.int32)
            py = 479 - ((points_xy[:, 0] - low[0]) * scale + margin).astype(np.int32)
            return px, py

        if obstacles.shape[0]:
            px, py = to_pixel(obstacles[:, :2])
            valid = (px >= 0) & (px < 480) & (py >= 0) & (py < 480)
            canvas[py[valid], px[valid]] = (235, 235, 235)

        if pose is not None and pose.shape == (4, 4):
            origin = pose[:2, 3]
            forward = origin + pose[:2, 0] * 0.5
            pixels = np.vstack((origin, forward))
            px, py = to_pixel(pixels)
            import cv2

            cv2.arrowedLine(
                canvas,
                (int(px[0]), int(py[0])),
                (int(px[1]), int(py[1])),
                (0, 255, 0),
                3,
                tipLength=0.35,
            )

        self.map_image.setImage(canvas, levels=(0, 255), autoLevels=False)
        self.map_box.setRange(QtCore.QRectF(0, 0, 480, 480), padding=0.02)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.stop.set()
        self.timer.stop()
        event.accept()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Passive Qt viewer for the G1 MID-360 SLAM and occupancy map"
    )
    parser.add_argument("--iface", default="eno2", help="robot-facing laptop NIC (default: eno2)")
    parser.add_argument("--host-ip", default=DEFAULT_HOST_IP, help="laptop IP expected by MID-360 config")
    parser.add_argument("--preset", choices=("indoor", "outdoor"), default="indoor")
    parser.add_argument("--mount", choices=("normal", "upside_down"), default="upside_down")
    parser.add_argument("--tilt-deg", type=float, default=0.0)
    parser.add_argument("--tilt-axis", choices=("x", "y", "z"), default="y")
    parser.add_argument(
        "--clearance-m",
        type=float,
        default=0.20,
        help="height above estimated ground considered occupied (default: 0.20 m)",
    )
    parser.add_argument("--max-ui-points", type=int, default=200_000)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate imports, SDK library and network configuration without opening the sensor",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.max_ui_points < 1:
        raise SystemExit("--max-ui-points must be positive")
    if args.clearance_m < 0:
        raise SystemExit("--clearance-m cannot be negative")

    actual_ip = _iface_ipv4(args.iface)
    if actual_ip != args.host_ip:
        raise SystemExit(
            f"Interface {args.iface!r} must have {args.host_ip}; detected {actual_ip or 'no IPv4 address'}"
        )

    sdk_lib = REPO_DIR / "livox-SDK2" / "build" / "sdk_core" / "liblivox_lidar_sdk_shared.so"
    if not sdk_lib.exists():
        raise SystemExit(f"Missing Livox SDK library: {sdk_lib}")

    if args.validate_only:
        print(f"Qt binding: {QT_LIB}")
        print(f"Interface: {args.iface} = {actual_ip}")
        print(f"Livox SDK: {sdk_lib}")
        print("Safety audit: sensor-only; no Unitree SDK/DDS/control imports")
        return 0

    os.chdir(REPO_DIR)
    shared = SharedMap()
    stop = threading.Event()
    app = QtWidgets.QApplication(sys.argv)
    window = MapWindow(shared, stop, args)
    worker = threading.Thread(
        target=_slam_worker, args=(shared, stop, args), daemon=True, name="mid360-slam"
    )

    signal.signal(signal.SIGINT, lambda *_: app.quit())
    app.aboutToQuit.connect(stop.set)
    window.show()
    worker.start()

    rc = app.exec()
    stop.set()
    worker.join(timeout=3.0)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
