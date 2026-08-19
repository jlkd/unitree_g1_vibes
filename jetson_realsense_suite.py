#!/usr/bin/env python3
"""Non-disruptive D435i depth, optional stereo-IR, and IMU sender for G1.

The normal process opens one RealSense pipeline containing depth, infrared 1,
infrared 2, accelerometer, and gyroscope. ``--rgbd-only`` skips the optional
infrared pair for devices whose raw Y8I transport cannot resolve two synthetic
Y8 streams alongside Z16. By default it deliberately does not request the
color stream, so Unitree's ``video_hub_pc4`` may continue providing RGB.

The explicit ``--paired-color`` mode requests BGR8 color in the same RealSense
frameset as Z16, aligns that color onto the native depth pixels, and carries
both losslessly in the metric TCP record. It is refused without the exact
video-service handoff acknowledgement. This process never stops, reconfigures,
or otherwise modifies ``video_hub_pc4`` and never creates an RGB UDP stream.

Laptop outputs
--------------
* UDP 5602, RTP/H.264 payload 97: optional colorized depth (visualization only)
* UDP 5603, RTP/H.264 payload 98: IR-left and IR-right side by side
* UDP 5605, JSON datagrams: raw accel/gyro plus roll/pitch estimate
* TCP 5604, ``G1D1`` records: raw metric Z16 depth plus calibration (default)
* TCP 5604, ``G1D2`` records: native Z16 plus depth-aligned BGR8 and the
  original active color calibration/extrinsics

H.264 depth is not metric data.  Z16 statistics are computed before encoding.
No Unitree service, firmware, kernel, or persistent configuration is changed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import signal
import socket
import struct
import sys
import threading
import time
from typing import Any, Optional, Sequence
import uuid
import zlib


DEFAULT_SERIAL = "346522073096"
DEFAULT_CLIENT_IP = "192.168.123.222"
DEFAULT_DEPTH_PORT = 5602
DEFAULT_IR_PORT = 5603
DEFAULT_IMU_PORT = 5605
DEFAULT_METRIC_DEPTH_PORT = 5604
METRIC_DEPTH_MAGIC = b"G1D1"
METRIC_DEPTH_PREFIX = struct.Struct("!4sII")
PAIRED_DEPTH_COLOR_MAGIC = b"G1D2"
PAIRED_DEPTH_COLOR_PREFIX = struct.Struct("!4sIII")
PAIRED_COLOR_ACK_TOKEN = "I_ACKNOWLEDGE_VIDEO_HUB_PC4_COLOR_HANDOFF"
PAIRED_COLOR_REGISTRATION = "aligned_to_depth"
PAIR_SKEW_MATCH_ABS_TOLERANCE_MS = 1.0e-6
DEFAULT_VIDEO_STARTUP_TIMEOUT_S = 10.0
DEFAULT_VIDEO_STALL_TIMEOUT_S = 5.0


def _load_dependencies() -> tuple[Any, Any, Any, Any]:
    try:
        import cv2
        import numpy as np
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python dependency. Export PYTHONPATH=$HOME/venvs/"
            "realsense-g1/site-packages before running this script."
        ) from exc

    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError) as exc:
        raise RuntimeError("GStreamer Python bindings are unavailable") from exc

    return cv2, np, rs, Gst


def _require_elements(gst: Any, names: Sequence[str]) -> None:
    missing = [name for name in names if gst.ElementFactory.find(name) is None]
    if missing:
        raise RuntimeError("Missing GStreamer elements: " + ", ".join(missing))


def _device_info(device: Any, field: Any, fallback: str = "unknown") -> str:
    try:
        if device.supports(field):
            return str(device.get_info(field))
    except Exception:
        pass
    return fallback


def _find_device(context: Any, rs: Any, serial: str) -> Any:
    devices = list(context.query_devices())
    for device in devices:
        if _device_info(device, rs.camera_info.serial_number, "") == serial:
            return device
    found = [_device_info(d, rs.camera_info.serial_number) for d in devices]
    raise RuntimeError(f"RealSense serial {serial} not found; detected: {found or 'none'}")


def _list_profiles(device: Any, rs: Any) -> None:
    print("Model:", _device_info(device, rs.camera_info.name))
    print("Serial:", _device_info(device, rs.camera_info.serial_number))
    print("Firmware:", _device_info(device, rs.camera_info.firmware_version))
    try:
        print("USB:", _device_info(device, rs.camera_info.usb_type_descriptor))
    except Exception:
        pass
    for sensor in device.query_sensors():
        print(f"\nSensor: {_device_info(sensor, rs.camera_info.name)}")
        rows: list[str] = []
        for profile in sensor.get_stream_profiles():
            try:
                stream = str(profile.stream_type())
                fmt = str(profile.format())
                index = int(profile.stream_index())
                fps = int(profile.fps())
                try:
                    video = profile.as_video_stream_profile()
                    detail = f"{video.width()}x{video.height()}@{fps}"
                except Exception:
                    detail = f"{fps} Hz"
                rows.append(f"  {stream}[{index}] {fmt} {detail}")
            except Exception as exc:
                rows.append(f"  unreadable profile: {exc}")
        for row in sorted(set(rows)):
            print(row)


def _find_color_calibration_profile(
    device: Any, rs: Any, width: int, height: int, fps: int
) -> Any:
    """Find calibration for the stock RGB mode without opening color."""

    fallbacks = []
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            try:
                video = profile.as_video_stream_profile()
            except RuntimeError:
                continue
            if profile.stream_type() != rs.stream.color:
                continue
            if video.width() != width or video.height() != height or video.fps() != fps:
                continue
            if profile.format() == rs.format.yuyv:
                return video
            fallbacks.append(video)
    if not fallbacks:
        raise RuntimeError(
            f"No {width}x{height}@{fps} color calibration profile was found"
        )
    return fallbacks[0]


def _intrinsics_payload(intrinsics: Any) -> dict[str, Any]:
    return {
        "width": int(intrinsics.width),
        "height": int(intrinsics.height),
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "ppx": float(intrinsics.ppx),
        "ppy": float(intrinsics.ppy),
        "model": str(intrinsics.model),
        "coeffs": [float(value) for value in intrinsics.coeffs],
    }


def _extrinsics_payload(extrinsics: Any) -> dict[str, Any]:
    return {
        "rotation": [float(value) for value in extrinsics.rotation],
        "translation_m": [float(value) for value in extrinsics.translation],
    }


def _paired_color_profile(args: argparse.Namespace) -> tuple[int, int, int]:
    """Resolve the opt-in color profile without changing legacy defaults."""

    return (
        int(
            args.width
            if args.paired_color_width is None
            else args.paired_color_width
        ),
        int(
            args.height
            if args.paired_color_height is None
            else args.paired_color_height
        ),
        int(args.fps if args.paired_color_fps is None else args.paired_color_fps),
    )


def _paired_transmitted_color_shape(args: argparse.Namespace) -> tuple[int, int, int]:
    """The registered BGR payload always occupies native depth pixels."""

    return int(args.height), int(args.width), 3


def _validated_pair_skew_ms(
    depth_timestamp_ms: float,
    color_timestamp_ms: float,
    maximum_skew_ms: float,
) -> float:
    """Return finite depth/color skew or reject the frameset fail-closed."""

    depth_ms = float(depth_timestamp_ms)
    color_ms = float(color_timestamp_ms)
    bound_ms = float(maximum_skew_ms)
    if not all(math.isfinite(value) for value in (depth_ms, color_ms, bound_ms)):
        raise RuntimeError("paired depth/color timestamps and skew bound must be finite")
    if bound_ms < 0.0:
        raise RuntimeError("paired depth/color skew bound cannot be negative")
    skew_ms = abs(depth_ms - color_ms)
    if skew_ms > bound_ms:
        raise RuntimeError(
            "paired depth/color frameset exceeds skew bound: "
            f"skew={skew_ms:.6f} ms bound={bound_ms:.6f} ms"
        )
    return skew_ms


def _timestamp_domain(frame: Any, label: str) -> str:
    """Return one explicit RealSense timestamp domain or fail closed."""

    try:
        domain = str(frame.get_frame_timestamp_domain()).strip()
    except Exception as exc:
        raise RuntimeError(f"{label} timestamp domain is unavailable: {exc}") from exc
    if not domain:
        raise RuntimeError(f"{label} timestamp domain is empty")
    return domain


def _validated_timestamp_domains(depth_domain: str, color_domain: str) -> str:
    """Require comparable depth/color timestamps from one named clock domain."""

    depth = str(depth_domain).strip()
    color = str(color_domain).strip()
    if not depth or not color:
        raise RuntimeError("paired depth/color timestamp domains must be non-empty")
    if depth != color:
        raise RuntimeError(
            "paired depth/color timestamp domains differ: "
            f"depth={depth!r} color={color!r}"
        )
    return depth


def _validated_declared_pair_skew_ms(
    depth_timestamp_ms: float,
    color_timestamp_ms: float,
    declared_skew_ms: float,
) -> float:
    """Require the declared skew to equal the two transmitted timestamps."""

    depth_ms = float(depth_timestamp_ms)
    color_ms = float(color_timestamp_ms)
    if not math.isfinite(depth_ms) or not math.isfinite(color_ms):
        raise ValueError(
            "paired G1D2 depth/color sensor timestamps must be finite"
        )
    recomputed = abs(depth_ms - color_ms)
    declared = float(declared_skew_ms)
    if not math.isfinite(declared) or declared < 0.0:
        raise ValueError("paired G1D2 pair_skew_ms must be finite and non-negative")
    if not math.isclose(
        declared,
        recomputed,
        rel_tol=1.0e-9,
        abs_tol=PAIR_SKEW_MATCH_ABS_TOLERANCE_MS,
    ):
        raise ValueError(
            "paired G1D2 pair_skew_ms does not match transmitted timestamps: "
            f"declared={declared:.9f} recomputed={recomputed:.9f}"
        )
    return recomputed


def _build_paired_color_aligner(rs: Any) -> Any:
    """Create the explicit librealsense color-to-native-depth registration."""

    return rs.align(rs.stream.depth)


def _aligned_color_frames(
    frames: Any, aligner: Any
) -> tuple[Any, Any, Any]:
    """Return native depth/source color plus color registered to depth pixels."""

    depth_frame = frames.get_depth_frame()
    source_color_frame = frames.get_color_frame()
    if not depth_frame or not source_color_frame:
        raise RuntimeError(
            "paired RGB-D frameset is missing native depth or source color"
        )
    try:
        aligned_frames = aligner.process(frames)
    except Exception as exc:
        raise RuntimeError(f"paired color-to-depth alignment failed: {exc}") from exc
    if aligned_frames is None:
        raise RuntimeError("paired color-to-depth alignment returned no frameset")
    aligned_depth_frame = aligned_frames.get_depth_frame()
    aligned_color_frame = aligned_frames.get_color_frame()
    if not aligned_depth_frame or not aligned_color_frame:
        raise RuntimeError(
            "paired color-to-depth alignment returned an incomplete frameset"
        )
    if int(aligned_depth_frame.get_frame_number()) != int(
        depth_frame.get_frame_number()
    ):
        raise RuntimeError(
            "paired color-to-depth alignment changed the native depth frame"
        )
    return depth_frame, source_color_frame, aligned_color_frame


@dataclass(frozen=True)
class MetricTcpStatus:
    client_connected: bool
    client_peer: str
    connection_sessions: int
    client_disconnects: int
    records_sent: int
    last_sent_sequence: int | None
    last_send_monotonic_ns: int | None
    last_disconnect_monotonic_ns: int | None
    last_disconnect_reason: str


class MetricDepthTcpServer:
    """Serve the latest raw Z16 frame to one passive laptop client."""

    def __init__(
        self,
        bind: str,
        port: int,
        publish_hz: float,
        compression_level: int,
        calibration: dict[str, Any],
        write_timeout_s: float = 2.0,
    ) -> None:
        self.bind = bind
        self.port = int(port)
        self.publish_hz = float(publish_hz)
        self.compression_level = int(compression_level)
        self.calibration = calibration
        self.write_timeout_s = float(write_timeout_s)
        if not math.isfinite(self.write_timeout_s) or self.write_timeout_s <= 0.0:
            raise ValueError("metric-depth TCP write timeout must be finite and positive")
        self.lock = threading.Lock()
        self.latest: tuple[int, Any, int, float, int] | None = None
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.error: str | None = None
        self.client_connected = False
        self.client_peer = ""
        self.connection_sessions = 0
        self.client_disconnects = 0
        self.records_sent = 0
        self.last_sent_sequence: int | None = None
        self.last_send_monotonic_ns: int | None = None
        self.last_disconnect_monotonic_ns: int | None = None
        self.last_disconnect_reason = "no client has disconnected"
        self.thread = threading.Thread(
            target=self._run, name="metric-depth-tcp", daemon=True
        )

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(2.0):
            raise RuntimeError("Metric-depth TCP server did not start")
        if self.error:
            raise RuntimeError(f"Metric-depth TCP server failed: {self.error}")

    def publish(
        self,
        sequence: int,
        depth: Any,
        frame_number: int,
        sensor_timestamp_ms: float,
    ) -> None:
        with self.lock:
            self.latest = (
                int(sequence),
                depth.copy(),
                int(frame_number),
                float(sensor_timestamp_ms),
                time.time_ns(),
            )

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def check(self) -> None:
        """Surface a failed transport thread to the owning capture process."""

        if self.error:
            raise RuntimeError(f"Metric-depth TCP server failed: {self.error}")
        if (
            self.ready.is_set()
            and not self.stop_event.is_set()
            and not self.thread.is_alive()
        ):
            raise RuntimeError("Metric-depth TCP server exited unexpectedly")

    def _snapshot(self) -> tuple[int, Any, int, float, int] | None:
        with self.lock:
            return self.latest

    def diagnostics(self) -> MetricTcpStatus:
        """Return transport-only state without touching the capture pipeline."""

        with self.lock:
            return MetricTcpStatus(
                client_connected=self.client_connected,
                client_peer=self.client_peer,
                connection_sessions=self.connection_sessions,
                client_disconnects=self.client_disconnects,
                records_sent=self.records_sent,
                last_sent_sequence=self.last_sent_sequence,
                last_send_monotonic_ns=self.last_send_monotonic_ns,
                last_disconnect_monotonic_ns=self.last_disconnect_monotonic_ns,
                last_disconnect_reason=self.last_disconnect_reason,
            )

    def _mark_client_connected(self, address: tuple[str, int]) -> None:
        with self.lock:
            self.client_connected = True
            self.client_peer = f"{address[0]}:{address[1]}"
            self.connection_sessions += 1

    def _mark_client_disconnected(self, reason: str) -> None:
        with self.lock:
            self.client_connected = False
            self.client_peer = ""
            self.client_disconnects += 1
            self.last_disconnect_monotonic_ns = time.monotonic_ns()
            self.last_disconnect_reason = str(reason)

    def _mark_record_sent(self, sequence: int) -> None:
        with self.lock:
            self.records_sent += 1
            self.last_sent_sequence = int(sequence)
            self.last_send_monotonic_ns = time.monotonic_ns()

    def _record(self, snapshot: tuple[int, Any, int, float, int]) -> bytes:
        sequence, depth, frame_number, sensor_timestamp_ms, host_time_ns = snapshot
        header = dict(self.calibration)
        header.update(
            {
                "protocol": 1,
                "shape": [int(depth.shape[0]), int(depth.shape[1])],
                "dtype": "uint16",
                "sequence": sequence,
                "frame_number": frame_number,
                "sensor_timestamp_ms": sensor_timestamp_ms,
                "host_time_ns": host_time_ns,
            }
        )
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        payload = zlib.compress(depth.tobytes(order="C"), self.compression_level)
        return (
            METRIC_DEPTH_PREFIX.pack(
                METRIC_DEPTH_MAGIC, len(header_bytes), len(payload)
            )
            + header_bytes
            + payload
        )

    def _serve(self, connection: socket.socket) -> None:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.settimeout(self.write_timeout_s)
        # A newly connected client must not receive a snapshot captured before
        # this TCP session.  Otherwise a frozen camera could be repeatedly
        # reconnected and the same frame would acquire a fresh receipt stamp on
        # the laptop.  Baseline the current sequence and wait for newer capture
        # evidence.
        baseline = self._snapshot()
        last_sequence = -1 if baseline is None else int(baseline[0])
        last_sent = 0.0
        period = 1.0 / self.publish_hz
        while not self.stop_event.wait(0.005):
            snapshot = self._snapshot()
            now = time.monotonic()
            if (
                snapshot is None
                or int(snapshot[0]) <= last_sequence
                or now - last_sent < period
            ):
                continue
            connection.sendall(self._record(snapshot))
            self._mark_record_sent(snapshot[0])
            last_sequence = snapshot[0]
            last_sent = now

    def _listener_message(self) -> str:
        return (
            f"Metric Z16 TCP listening on {self.bind}:{self.port} "
            f"at {self.publish_hz:.1f} Hz"
        )

    def _run(self) -> None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind((self.bind, self.port))
                server.listen(1)
                server.settimeout(0.5)
                self.ready.set()
                print(self._listener_message(), flush=True)
                while not self.stop_event.is_set():
                    try:
                        connection, address = server.accept()
                    except socket.timeout:
                        continue
                    self._mark_client_connected(address)
                    print(f"Metric-depth client: {address[0]}:{address[1]}", flush=True)
                    disconnect_reason = "server stop requested"
                    try:
                        with connection:
                            self._serve(connection)
                    except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                        disconnect_reason = f"{type(exc).__name__}: {exc}"
                    finally:
                        self._mark_client_disconnected(disconnect_reason)
                        print(
                            "Metric-depth client disconnected: "
                            f"{disconnect_reason}",
                            flush=True,
                        )
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()


class PairedDepthColorTcpServer(MetricDepthTcpServer):
    """Serve one lossless native-Z16/depth-aligned-BGR8 G1D2 record."""

    def __init__(
        self,
        bind: str,
        port: int,
        publish_hz: float,
        compression_level: int,
        calibration: dict[str, Any],
        capture_session_id: str,
        device_model: str,
        device_serial: str,
        device_firmware: str,
        write_timeout_s: float = 2.0,
    ) -> None:
        session_id = str(capture_session_id).strip()
        if not session_id:
            raise ValueError("capture_session_id must be non-empty")
        self.capture_session_id = session_id
        identity = {
            "device_model": str(device_model).strip(),
            "device_serial": str(device_serial).strip(),
            "device_firmware": str(device_firmware).strip(),
        }
        for name, value in identity.items():
            if not value:
                raise ValueError(f"{name} must be non-empty")
        self.device_identity = identity
        super().__init__(
            bind,
            port,
            publish_hz,
            compression_level,
            calibration,
            write_timeout_s,
        )

    def publish(
        self,
        sequence: int,
        depth: Any,
        depth_frame_number: int,
        depth_sensor_timestamp_ms: float,
        depth_timestamp_domain: str,
        color_bgr: Any,
        color_frame_number: int,
        color_sensor_timestamp_ms: float,
        color_timestamp_domain: str,
        pair_skew_ms: float,
    ) -> None:
        with self.lock:
            self.latest = (
                int(sequence),
                depth.copy(),
                int(depth_frame_number),
                float(depth_sensor_timestamp_ms),
                str(depth_timestamp_domain),
                color_bgr.copy(),
                int(color_frame_number),
                float(color_sensor_timestamp_ms),
                str(color_timestamp_domain),
                float(pair_skew_ms),
                time.time_ns(),
            )

    def _record(self, snapshot: tuple[Any, ...]) -> bytes:
        (
            sequence,
            depth,
            depth_frame_number,
            depth_sensor_timestamp_ms,
            depth_timestamp_domain,
            color_bgr,
            color_frame_number,
            color_sensor_timestamp_ms,
            color_timestamp_domain,
            pair_skew_ms,
            host_time_ns,
        ) = snapshot
        if getattr(depth, "ndim", None) != 2:
            raise ValueError("paired G1D2 depth must have shape (height, width)")
        if getattr(color_bgr, "ndim", None) != 3 or color_bgr.shape[2] != 3:
            raise ValueError("paired G1D2 color must have shape (height, width, 3)")
        if tuple(color_bgr.shape[:2]) != tuple(depth.shape):
            raise ValueError(
                "depth-aligned paired G1D2 color pixels must match native depth shape"
            )
        if str(depth.dtype) != "uint16":
            raise ValueError("paired G1D2 depth must use uint16")
        if str(color_bgr.dtype) != "uint8":
            raise ValueError("paired G1D2 color must use uint8")
        common_timestamp_domain = _validated_timestamp_domains(
            depth_timestamp_domain,
            color_timestamp_domain,
        )
        skew_ms = _validated_declared_pair_skew_ms(
            depth_sensor_timestamp_ms,
            color_sensor_timestamp_ms,
            pair_skew_ms,
        )

        header = dict(self.calibration)
        header.update(
            {
                "protocol": 2,
                "shape": [int(depth.shape[0]), int(depth.shape[1])],
                "dtype": "uint16",
                "sequence": int(sequence),
                "frame_number": int(depth_frame_number),
                "sensor_timestamp_ms": float(depth_sensor_timestamp_ms),
                "host_time_ns": int(host_time_ns),
                "capture_session_id": self.capture_session_id,
                **self.device_identity,
                "color_registration": PAIRED_COLOR_REGISTRATION,
                "color_shape": [
                    int(color_bgr.shape[0]),
                    int(color_bgr.shape[1]),
                    int(color_bgr.shape[2]),
                ],
                "color_dtype": "uint8",
                "color_encoding": "bgr8",
                "color_frame_number": int(color_frame_number),
                "color_sensor_timestamp_ms": float(color_sensor_timestamp_ms),
                "depth_timestamp_domain": common_timestamp_domain,
                "color_timestamp_domain": common_timestamp_domain,
                "pair_skew_ms": skew_ms,
            }
        )
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        depth_payload = zlib.compress(
            depth.tobytes(order="C"), self.compression_level
        )
        color_payload = zlib.compress(
            color_bgr.tobytes(order="C"), self.compression_level
        )
        return (
            PAIRED_DEPTH_COLOR_PREFIX.pack(
                PAIRED_DEPTH_COLOR_MAGIC,
                len(header_bytes),
                len(depth_payload),
                len(color_payload),
            )
            + header_bytes
            + depth_payload
            + color_payload
        )

    def _listener_message(self) -> str:
        return (
            "Paired lossless native Z16+depth-aligned BGR8 G1D2 TCP "
            "listening on "
            f"{self.bind}:{self.port} at {self.publish_hz:.1f} Hz; "
            f"capture_session_id={self.capture_session_id}"
        )


@dataclass
class VideoSender:
    gst: Any
    name: str
    width: int
    height: int
    fps: int
    client_ip: str
    port: int
    payload: int
    bitrate: int
    pipeline: Any = None
    source: Any = None
    bus: Any = None
    started: bool = False

    def build(self) -> None:
        caps = (
            f"video/x-raw,format=BGR,width={self.width},height={self.height},"
            f"framerate={self.fps}/1"
        )
        description = (
            f"appsrc name={self.name}_src is-live=true do-timestamp=true "
            f"block=false format=time caps={caps} ! "
            "queue max-size-buffers=2 leaky=downstream ! "
            "videoconvert ! nvvidconv ! "
            f"nvv4l2h264enc bitrate={self.bitrate} insert-sps-pps=true "
            f"idrinterval={self.fps} ! "
            f"rtph264pay config-interval=1 pt={self.payload} ! "
            f"udpsink host={self.client_ip} port={self.port} sync=false async=false"
        )
        self.pipeline = self.gst.parse_launch(description)
        self.source = self.pipeline.get_by_name(f"{self.name}_src")
        if self.source is None:
            raise RuntimeError(f"GStreamer did not create {self.name} appsrc")
        self.bus = self.pipeline.get_bus()

    def start(self) -> None:
        result = self.pipeline.set_state(self.gst.State.PLAYING)
        if result == self.gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"{self.name} pipeline failed to enter PLAYING")
        self.started = True

    def check(self) -> None:
        message = self.bus.pop_filtered(self.gst.MessageType.ERROR | self.gst.MessageType.EOS)
        if message is None:
            return
        if message.type == self.gst.MessageType.ERROR:
            error, debug = message.parse_error()
            raise RuntimeError(f"{self.name} GStreamer error: {error}; {debug or 'no details'}")
        raise RuntimeError(f"{self.name} pipeline reached unexpected EOS")

    def push(self, image: Any) -> None:
        if image.shape != (self.height, self.width, 3):
            raise RuntimeError(f"{self.name} unexpected frame shape {image.shape}")
        buffer = self.gst.Buffer.new_allocate(None, image.nbytes, None)
        buffer.fill(0, image.tobytes())
        buffer.duration = self.gst.util_uint64_scale_int(1, self.gst.SECOND, self.fps)
        result = self.source.emit("push-buffer", buffer)
        if result != self.gst.FlowReturn.OK:
            raise RuntimeError(f"{self.name} push-buffer failed: {result}")

    def stop(self) -> None:
        if self.source is not None:
            try:
                self.source.emit("end-of-stream")
            except Exception:
                pass
        if self.pipeline is not None:
            self.pipeline.set_state(self.gst.State.NULL)
        self.started = False


class CaptureState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.depth: Any = None
        self.color_bgr: Any = None
        self.ir_left: Any = None
        self.ir_right: Any = None
        self.video_seq = 0
        self.video_timestamp_ms: float | None = None
        self.depth_frame_number = 0
        self.depth_timestamp_domain: str | None = None
        self.color_timestamp_ms: float | None = None
        self.color_frame_number = 0
        self.color_timestamp_domain: str | None = None
        self.pair_skew_ms: float | None = None
        self.paired_frames_dropped = 0
        self.consecutive_pair_failures = 0
        self.last_pair_error = ""
        self.accel: tuple[float, float, float] | None = None
        self.accel_timestamp_ms: float | None = None
        self.gyro: tuple[float, float, float] | None = None
        self.gyro_timestamp_ms: float | None = None
        self.frameset_callbacks = 0
        self.depth_frames_seen = 0
        self.ir_left_frames_seen = 0
        self.ir_right_frames_seen = 0
        self.motion_callbacks = 0
        self.last_frameset_monotonic_ns: int | None = None
        self.last_depth_monotonic_ns: int | None = None
        self.last_ir_left_monotonic_ns: int | None = None
        self.last_ir_right_monotonic_ns: int | None = None
        self.last_video_monotonic_ns: int | None = None
        self.last_motion_monotonic_ns: int | None = None
        self.callback_error: str | None = None


def _monotonic_age_s(now_ns: int, event_ns: int | None) -> float | None:
    if event_ns is None:
        return None
    return max(0.0, (int(now_ns) - int(event_ns)) / 1.0e9)


def _format_age_s(age_s: float | None) -> str:
    return "never" if age_s is None else f"{age_s:.3f}s"


def _capture_progress_error(
    *,
    now_monotonic_ns: int,
    pipeline_started_monotonic_ns: int,
    video_seq: int,
    last_video_monotonic_ns: int | None,
    startup_timeout_s: float,
    stall_timeout_s: float,
    frameset_callbacks: int,
    depth_frames_seen: int,
    ir_left_frames_seen: int,
    ir_right_frames_seen: int,
    motion_callbacks: int,
    last_frameset_monotonic_ns: int | None,
    last_depth_monotonic_ns: int | None,
    last_ir_left_monotonic_ns: int | None,
    last_ir_right_monotonic_ns: int | None,
    last_motion_monotonic_ns: int | None,
) -> str | None:
    """Explain bounded RealSense video non-progress without resetting hardware."""

    startup_age_s = _monotonic_age_s(
        now_monotonic_ns, pipeline_started_monotonic_ns
    )
    video_age_s = _monotonic_age_s(now_monotonic_ns, last_video_monotonic_ns)
    if int(video_seq) <= 0:
        if startup_age_s is not None and startup_age_s > float(startup_timeout_s):
            reason = (
                "RealSense video startup timed out: no complete video frame was "
                f"accepted in {startup_age_s:.3f}s"
            )
        else:
            return None
    elif video_age_s is not None and video_age_s > float(stall_timeout_s):
        reason = (
            "RealSense video stalled: no complete video frame was accepted for "
            f"{video_age_s:.3f}s"
        )
    else:
        return None

    frameset_age_s = _monotonic_age_s(
        now_monotonic_ns, last_frameset_monotonic_ns
    )
    depth_age_s = _monotonic_age_s(now_monotonic_ns, last_depth_monotonic_ns)
    ir_left_age_s = _monotonic_age_s(
        now_monotonic_ns, last_ir_left_monotonic_ns
    )
    ir_right_age_s = _monotonic_age_s(
        now_monotonic_ns, last_ir_right_monotonic_ns
    )
    motion_age_s = _monotonic_age_s(now_monotonic_ns, last_motion_monotonic_ns)
    return (
        f"{reason}; framesets={int(frameset_callbacks)} "
        f"frameset_age={_format_age_s(frameset_age_s)} "
        f"depth_frames={int(depth_frames_seen)} "
        f"depth_age={_format_age_s(depth_age_s)} "
        f"ir_left_frames={int(ir_left_frames_seen)} "
        f"ir_left_age={_format_age_s(ir_left_age_s)} "
        f"ir_right_frames={int(ir_right_frames_seen)} "
        f"ir_right_age={_format_age_s(ir_right_age_s)} "
        f"motion_callbacks={int(motion_callbacks)} "
        f"motion_age={_format_age_s(motion_age_s)}. "
        "The sender stopped fail-closed and did not reset the camera or any "
        "Unitree service."
    )


def _record_paired_frame_failure(
    state: CaptureState,
    error: BaseException,
    *,
    max_consecutive_failures: int,
) -> None:
    """Drop one invalid pair and latch fatal state only after a bounded streak."""

    detail = f"{type(error).__name__}: {error}"
    with state.lock:
        state.paired_frames_dropped += 1
        state.consecutive_pair_failures += 1
        state.last_pair_error = detail
        if state.consecutive_pair_failures >= int(max_consecutive_failures):
            state.callback_error = (
                "paired RGB-D validation failed for "
                f"{state.consecutive_pair_failures} consecutive frames; last={detail}"
            )


class OrientationEstimate:
    """Small complementary-filter diagnostic, not an absolute heading source."""

    def __init__(self) -> None:
        self.roll = 0.0
        self.pitch = 0.0
        self.last_gyro_ms: float | None = None
        self.initialized = False

    def update(
        self,
        accel: tuple[float, float, float] | None,
        gyro: tuple[float, float, float] | None,
        gyro_ms: float | None,
    ) -> tuple[float, float]:
        if accel is not None:
            ax, ay, az = accel
            roll_acc = math.atan2(ay, az)
            pitch_acc = math.atan2(-ax, math.sqrt(ay * ay + az * az))
            if not self.initialized:
                self.roll, self.pitch = roll_acc, pitch_acc
                self.initialized = True
        else:
            roll_acc, pitch_acc = self.roll, self.pitch

        if gyro is not None and gyro_ms is not None and self.last_gyro_ms is not None:
            dt = max(0.0, min((gyro_ms - self.last_gyro_ms) / 1000.0, 0.1))
            self.roll += gyro[0] * dt
            self.pitch += gyro[1] * dt
        if gyro_ms is not None:
            self.last_gyro_ms = gyro_ms
        if self.initialized:
            alpha = 0.98
            self.roll = alpha * self.roll + (1.0 - alpha) * roll_acc
            self.pitch = alpha * self.pitch + (1.0 - alpha) * pitch_acc
        return math.degrees(self.roll), math.degrees(self.pitch)


def _centre_distance(depth: Any, scale: float, np: Any) -> Optional[float]:
    height, width = depth.shape
    patch = depth[height // 2 - 2 : height // 2 + 3, width // 2 - 2 : width // 2 + 3]
    valid = patch[patch > 0]
    return None if not valid.size else float(np.median(valid)) * scale


def _video_senders_for_args(
    args: argparse.Namespace, Gst: Any
) -> tuple[VideoSender | None, VideoSender | None, list[VideoSender]]:
    """Construct only explicitly enabled lossy preview transports."""

    depth_sender = None
    ir_sender = None
    video_senders: list[VideoSender] = []
    if not args.no_depth_preview:
        depth_sender = VideoSender(
            Gst,
            "depth",
            args.width,
            args.height,
            args.fps,
            args.client_ip,
            args.depth_port,
            97,
            args.depth_bitrate,
        )
        video_senders.append(depth_sender)
    if not args.rgbd_only:
        ir_sender = VideoSender(
            Gst,
            "ir",
            args.width * 2,
            args.height,
            args.fps,
            args.client_ip,
            args.ir_port,
            98,
            args.ir_bitrate,
        )
        video_senders.append(ir_sender)
    return depth_sender, ir_sender, video_senders


def run(args: argparse.Namespace) -> None:
    _validate_arguments(args)
    paired_color_width, paired_color_height, paired_color_fps = (
        _paired_color_profile(args)
    )
    capture_session_id = str(uuid.uuid4()) if args.paired_color else None
    cv2, np, rs, Gst = _load_dependencies()
    Gst.init(None)
    depth_sender, ir_sender, video_senders = _video_senders_for_args(args, Gst)
    if video_senders:
        _require_elements(
            Gst,
            (
                "appsrc",
                "queue",
                "videoconvert",
                "nvvidconv",
                "nvv4l2h264enc",
                "rtph264pay",
                "udpsink",
            ),
        )
    for sender in video_senders:
        sender.build()

    if args.validate_only:
        for sender in video_senders:
            sender.pipeline.set_state(Gst.State.NULL)
        if video_senders:
            validated = " and ".join(sender.name for sender in video_senders)
            print(f"Validated NVIDIA H.264 pipelines for {validated}.")
        else:
            print("Validated configuration with no H.264 preview pipelines enabled.")
        print("No RealSense device, network stream, or Unitree service was opened.")
        return

    context = rs.context()
    device = _find_device(context, rs, args.serial)
    if args.list_profiles:
        _list_profiles(device, rs)
        return

    print("RealSense model:", _device_info(device, rs.camera_info.name))
    print("Serial:", _device_info(device, rs.camera_info.serial_number))
    print("Firmware:", _device_info(device, rs.camera_info.firmware_version))

    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    if args.paired_color:
        config.enable_stream(
            rs.stream.color,
            paired_color_width,
            paired_color_height,
            rs.format.bgr8,
            paired_color_fps,
        )
    if not args.rgbd_only:
        config.enable_stream(
            rs.stream.infrared, 1, args.width, args.height, rs.format.y8, args.fps
        )
        config.enable_stream(
            rs.stream.infrared, 2, args.width, args.height, rs.format.y8, args.fps
        )
    config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, args.accel_rate)
    config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, args.gyro_rate)

    state = CaptureState()
    rs_pipeline = rs.pipeline(context)
    paired_color_aligner = (
        _build_paired_color_aligner(rs) if args.paired_color else None
    )
    rs_started = False
    stop_requested = threading.Event()

    def callback(frame: Any) -> None:
        try:
            callback_monotonic_ns = time.monotonic_ns()
            if frame.is_frameset():
                frames = frame.as_frameset()
                with state.lock:
                    state.frameset_callbacks += 1
                    state.last_frameset_monotonic_ns = callback_monotonic_ns
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    with state.lock:
                        state.depth_frames_seen += 1
                        state.last_depth_monotonic_ns = callback_monotonic_ns
                source_color_frame = None
                aligned_color_frame = None
                if args.paired_color:
                    try:
                        if paired_color_aligner is None:
                            raise RuntimeError("paired color aligner is unavailable")
                        (
                            depth_frame,
                            source_color_frame,
                            aligned_color_frame,
                        ) = _aligned_color_frames(frames, paired_color_aligner)
                    except Exception as exc:
                        _record_paired_frame_failure(
                            state,
                            exc,
                            max_consecutive_failures=(
                                args.paired_color_max_consecutive_failures
                            ),
                        )
                        return
                ir_left = None if args.rgbd_only else frames.get_infrared_frame(1)
                ir_right = None if args.rgbd_only else frames.get_infrared_frame(2)
                if ir_left or ir_right:
                    with state.lock:
                        if ir_left:
                            state.ir_left_frames_seen += 1
                            state.last_ir_left_monotonic_ns = callback_monotonic_ns
                        if ir_right:
                            state.ir_right_frames_seen += 1
                            state.last_ir_right_monotonic_ns = callback_monotonic_ns
                if depth_frame and (args.rgbd_only or (ir_left and ir_right)):
                    depth = np.asanyarray(depth_frame.get_data()).copy()
                    depth_timestamp_ms = float(depth_frame.get_timestamp())
                    depth_timestamp_domain = None
                    color_bgr = None
                    color_timestamp_ms = None
                    color_frame_number = 0
                    color_timestamp_domain = None
                    pair_skew_ms = None
                    if source_color_frame is not None:
                        try:
                            depth_timestamp_domain = _timestamp_domain(
                                depth_frame, "depth"
                            )
                            color_timestamp_domain = _timestamp_domain(
                                source_color_frame, "color"
                            )
                            _validated_timestamp_domains(
                                depth_timestamp_domain,
                                color_timestamp_domain,
                            )
                            color_timestamp_ms = float(
                                source_color_frame.get_timestamp()
                            )
                            pair_skew_ms = _validated_pair_skew_ms(
                                depth_timestamp_ms,
                                color_timestamp_ms,
                                args.paired_color_max_skew_ms,
                            )
                            color_bgr = np.asanyarray(
                                aligned_color_frame.get_data()
                            ).copy()
                            color_frame_number = int(
                                source_color_frame.get_frame_number()
                            )
                        except Exception as exc:
                            _record_paired_frame_failure(
                                state,
                                exc,
                                max_consecutive_failures=(
                                    args.paired_color_max_consecutive_failures
                                ),
                            )
                            return
                    left = (
                        None
                        if ir_left is None
                        else np.asanyarray(ir_left.get_data()).copy()
                    )
                    right = (
                        None
                        if ir_right is None
                        else np.asanyarray(ir_right.get_data()).copy()
                    )
                    with state.lock:
                        state.depth = depth
                        state.color_bgr = color_bgr
                        state.ir_left = left
                        state.ir_right = right
                        state.video_timestamp_ms = depth_timestamp_ms
                        state.depth_frame_number = int(depth_frame.get_frame_number())
                        state.depth_timestamp_domain = depth_timestamp_domain
                        state.color_timestamp_ms = color_timestamp_ms
                        state.color_frame_number = color_frame_number
                        state.color_timestamp_domain = color_timestamp_domain
                        state.pair_skew_ms = pair_skew_ms
                        if args.paired_color:
                            state.consecutive_pair_failures = 0
                        state.video_seq += 1
                        state.last_video_monotonic_ns = callback_monotonic_ns
                return

            if frame.is_motion_frame():
                motion = frame.as_motion_frame().get_motion_data()
                values = (float(motion.x), float(motion.y), float(motion.z))
                timestamp = float(frame.get_timestamp())
                stream_type = frame.get_profile().stream_type()
                with state.lock:
                    state.motion_callbacks += 1
                    state.last_motion_monotonic_ns = callback_monotonic_ns
                    if stream_type == rs.stream.accel:
                        state.accel = values
                        state.accel_timestamp_ms = timestamp
                    elif stream_type == rs.stream.gyro:
                        state.gyro = values
                        state.gyro_timestamp_ms = timestamp
        except BaseException as exc:
            with state.lock:
                state.callback_error = f"{type(exc).__name__}: {exc}"

    def request_stop(_signum: int, _frame: Any) -> None:
        stop_requested.set()

    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    imu_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    orientation = OrientationEstimate()
    last_video_seq = -1
    last_imu_send = 0.0
    last_report = time.monotonic()
    video_frames = 0
    latest_valid = 0.0
    latest_centre: Optional[float] = None
    metric_server: MetricDepthTcpServer | PairedDepthColorTcpServer | None = None
    pipeline_started_monotonic_ns: int | None = None

    try:
        for sender in video_senders:
            sender.start()
        profile = rs_pipeline.start(config, callback)
        rs_started = True
        pipeline_started_monotonic_ns = time.monotonic_ns()
        active_device = profile.get_device()
        depth_scale = float(active_device.first_depth_sensor().get_depth_scale())
        if not args.no_metric_depth_tcp:
            depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            if args.paired_color:
                color_profile = profile.get_stream(
                    rs.stream.color
                ).as_video_stream_profile()
            else:
                color_profile = _find_color_calibration_profile(
                    active_device,
                    rs,
                    args.color_calibration_width,
                    args.color_calibration_height,
                    args.color_calibration_fps,
                )
            calibration = {
                "depth_scale_m": depth_scale,
                "depth_intrinsics": _intrinsics_payload(depth_profile.get_intrinsics()),
                "color_intrinsics": _intrinsics_payload(color_profile.get_intrinsics()),
                "depth_to_color": _extrinsics_payload(
                    depth_profile.get_extrinsics_to(color_profile)
                ),
            }
            if args.paired_color:
                metric_server = PairedDepthColorTcpServer(
                    args.metric_depth_bind,
                    args.metric_depth_port,
                    args.metric_depth_rate,
                    args.metric_depth_compression,
                    calibration,
                    str(capture_session_id),
                    _device_info(active_device, rs.camera_info.name),
                    _device_info(active_device, rs.camera_info.serial_number),
                    _device_info(active_device, rs.camera_info.firmware_version),
                    args.metric_depth_write_timeout_s,
                )
            else:
                metric_server = MetricDepthTcpServer(
                    args.metric_depth_bind,
                    args.metric_depth_port,
                    args.metric_depth_rate,
                    args.metric_depth_compression,
                    calibration,
                    args.metric_depth_write_timeout_s,
                )
            metric_server.start()
        print(f"Depth scale: {depth_scale:.9f} m/unit")
        print(
            (
                "Depth RTP pt97 disabled (--no-depth-preview); "
                if args.no_depth_preview
                else f"Depth RTP pt97 -> {args.client_ip}:{args.depth_port}; "
            )
            + (
                "stereo IR disabled (--rgbd-only); "
                if args.rgbd_only
                else f"stereo IR RTP pt98 -> {args.client_ip}:{args.ir_port}; "
            )
            + f"IMU JSON -> {args.client_ip}:{args.imu_port}"
        )
        if metric_server is not None:
            if args.paired_color:
                print(
                    f"Paired lossless native Z16+depth-aligned BGR8 G1D2 TCP -> "
                    f"{args.metric_depth_bind}:{args.metric_depth_port} "
                    f"(passive clients only); capture_session_id="
                    f"{capture_session_id}; pair_skew_bound="
                    f"{args.paired_color_max_skew_ms:.3f} ms; "
                    f"color_registration={PAIRED_COLOR_REGISTRATION}"
                )
            else:
                print(
                    f"Metric Z16 TCP -> {args.metric_depth_bind}:"
                    f"{args.metric_depth_port} (passive clients only)"
                )
        if args.paired_color:
            print(
                "video_hub_pc4 was not stopped or modified; D435i BGR8 color "
                "was requested only under the explicit operator handoff, "
                "aligned onto native depth pixels, and carried inside G1D2; "
                "no RGB UDP stream or new port was created."
            )
        else:
            print(
                "video_hub_pc4 was not stopped; the RealSense color stream "
                "was not requested."
            )

        while not stop_requested.wait(0.005):
            for sender in video_senders:
                sender.check()
            if metric_server is not None:
                metric_server.check()
            with state.lock:
                callback_error = state.callback_error
                seq = state.video_seq
                if seq != last_video_seq:
                    depth16 = None if state.depth is None else state.depth.copy()
                    color_bgr = (
                        None
                        if state.color_bgr is None
                        else state.color_bgr.copy()
                    )
                    ir_left = None if state.ir_left is None else state.ir_left.copy()
                    ir_right = None if state.ir_right is None else state.ir_right.copy()
                    video_timestamp_ms = state.video_timestamp_ms
                    depth_frame_number = state.depth_frame_number
                    depth_timestamp_domain = state.depth_timestamp_domain
                    color_timestamp_ms = state.color_timestamp_ms
                    color_frame_number = state.color_frame_number
                    color_timestamp_domain = state.color_timestamp_domain
                    pair_skew_ms = state.pair_skew_ms
                else:
                    depth16 = color_bgr = ir_left = ir_right = None
                    video_timestamp_ms = state.video_timestamp_ms
                    depth_frame_number = state.depth_frame_number
                    depth_timestamp_domain = state.depth_timestamp_domain
                    color_timestamp_ms = state.color_timestamp_ms
                    color_frame_number = state.color_frame_number
                    color_timestamp_domain = state.color_timestamp_domain
                    pair_skew_ms = state.pair_skew_ms
                paired_frames_dropped = state.paired_frames_dropped
                consecutive_pair_failures = state.consecutive_pair_failures
                last_pair_error = state.last_pair_error
                accel = state.accel
                accel_ms = state.accel_timestamp_ms
                gyro = state.gyro
                gyro_ms = state.gyro_timestamp_ms
                frameset_callbacks = state.frameset_callbacks
                depth_frames_seen = state.depth_frames_seen
                ir_left_frames_seen = state.ir_left_frames_seen
                ir_right_frames_seen = state.ir_right_frames_seen
                motion_callbacks = state.motion_callbacks
                last_frameset_monotonic_ns = state.last_frameset_monotonic_ns
                last_depth_monotonic_ns = state.last_depth_monotonic_ns
                last_ir_left_monotonic_ns = state.last_ir_left_monotonic_ns
                last_ir_right_monotonic_ns = state.last_ir_right_monotonic_ns
                last_video_monotonic_ns = state.last_video_monotonic_ns
                last_motion_monotonic_ns = state.last_motion_monotonic_ns
            if callback_error:
                raise RuntimeError(f"RealSense callback failed: {callback_error}")
            if pipeline_started_monotonic_ns is None:
                raise RuntimeError("RealSense progress clock was not initialized")
            progress_now_ns = time.monotonic_ns()
            progress_error = _capture_progress_error(
                now_monotonic_ns=progress_now_ns,
                pipeline_started_monotonic_ns=pipeline_started_monotonic_ns,
                video_seq=seq,
                last_video_monotonic_ns=last_video_monotonic_ns,
                startup_timeout_s=args.video_startup_timeout_s,
                stall_timeout_s=args.video_stall_timeout_s,
                frameset_callbacks=frameset_callbacks,
                depth_frames_seen=depth_frames_seen,
                ir_left_frames_seen=ir_left_frames_seen,
                ir_right_frames_seen=ir_right_frames_seen,
                motion_callbacks=motion_callbacks,
                last_frameset_monotonic_ns=last_frameset_monotonic_ns,
                last_depth_monotonic_ns=last_depth_monotonic_ns,
                last_ir_left_monotonic_ns=last_ir_left_monotonic_ns,
                last_ir_right_monotonic_ns=last_ir_right_monotonic_ns,
                last_motion_monotonic_ns=last_motion_monotonic_ns,
            )
            if progress_error:
                raise RuntimeError(progress_error)

            if depth16 is not None and (
                args.rgbd_only or (ir_left is not None and ir_right is not None)
            ) and (not args.paired_color or color_bgr is not None):
                if depth16.shape != (args.height, args.width):
                    raise RuntimeError(f"Unexpected depth shape: {depth16.shape}")
                if args.paired_color:
                    expected_color_shape = _paired_transmitted_color_shape(args)
                    if color_bgr.shape != expected_color_shape:
                        raise RuntimeError(
                            "Unexpected paired BGR8 color shape: "
                            f"{color_bgr.shape}; expected {expected_color_shape}"
                        )
                    if color_bgr.dtype != np.uint8:
                        raise RuntimeError(
                            f"Unexpected paired color dtype: {color_bgr.dtype}"
                        )
                valid = depth16 > 0
                latest_valid = float(valid.mean() * 100.0)
                latest_centre = _centre_distance(depth16, depth_scale, np)
                if depth_sender is not None:
                    max_units = max(1.0, args.max_depth / depth_scale)
                    depth8 = cv2.convertScaleAbs(
                        np.clip(depth16, 0, max_units), alpha=255.0 / max_units
                    )
                    depth_preview_bgr = cv2.applyColorMap(
                        depth8, cv2.COLORMAP_TURBO
                    )
                    depth_preview_bgr[~valid] = 0
                    depth_sender.push(np.ascontiguousarray(depth_preview_bgr))
                if ir_sender is not None:
                    ir_pair = np.hstack((ir_left, ir_right))
                    ir_bgr = cv2.cvtColor(ir_pair, cv2.COLOR_GRAY2BGR)
                    ir_sender.push(np.ascontiguousarray(ir_bgr))
                if metric_server is not None:
                    if args.paired_color:
                        if (
                            pair_skew_ms is None
                            or color_timestamp_ms is None
                            or depth_timestamp_domain is None
                            or color_timestamp_domain is None
                        ):
                            raise RuntimeError(
                                "paired color metadata disappeared before G1D2 publish"
                            )
                        metric_server.publish(
                            seq,
                            depth16,
                            depth_frame_number,
                            float(video_timestamp_ms or 0.0),
                            depth_timestamp_domain,
                            color_bgr,
                            color_frame_number,
                            color_timestamp_ms,
                            color_timestamp_domain,
                            pair_skew_ms,
                        )
                    else:
                        metric_server.publish(
                            seq,
                            depth16,
                            depth_frame_number,
                            float(video_timestamp_ms or 0.0),
                        )
                last_video_seq = seq
                video_frames += 1

            now = time.monotonic()
            if now - last_imu_send >= 1.0 / args.imu_send_rate and (accel or gyro):
                roll, pitch = orientation.update(accel, gyro, gyro_ms)
                telemetry_now_ns = time.monotonic_ns()
                video_capture_age_s = _monotonic_age_s(
                    telemetry_now_ns, last_video_monotonic_ns
                )
                tcp = metric_server.diagnostics() if metric_server is not None else None
                tcp_last_send_age_s = (
                    None
                    if tcp is None
                    else _monotonic_age_s(
                        telemetry_now_ns, tcp.last_send_monotonic_ns
                    )
                )
                tcp_last_disconnect_age_s = (
                    None
                    if tcp is None
                    else _monotonic_age_s(
                        telemetry_now_ns, tcp.last_disconnect_monotonic_ns
                    )
                )
                packet = {
                    "schema": "g1-realsense-imu-v1",
                    "serial": args.serial,
                    "sequence": seq,
                    "sent_monotonic_ns": telemetry_now_ns,
                    "video_timestamp_ms": video_timestamp_ms,
                    "accel_m_s2": accel,
                    "accel_timestamp_ms": accel_ms,
                    "gyro_rad_s": gyro,
                    "gyro_timestamp_ms": gyro_ms,
                    "roll_deg_estimate": roll,
                    "pitch_deg_estimate": pitch,
                    # Optional sender-health fields.  They preserve the v1
                    # schema and are ignored by older tolerant receivers.
                    "video_capture_age_ms": (
                        None
                        if video_capture_age_s is None
                        else video_capture_age_s * 1000.0
                    ),
                    "frameset_callbacks": frameset_callbacks,
                    "depth_frames_seen": depth_frames_seen,
                    "ir_left_frames_seen": ir_left_frames_seen,
                    "ir_right_frames_seen": ir_right_frames_seen,
                    "motion_callbacks": motion_callbacks,
                    "tcp_client_connected": (
                        False if tcp is None else tcp.client_connected
                    ),
                    "tcp_client_peer": "" if tcp is None else tcp.client_peer,
                    "tcp_connection_sessions": (
                        0 if tcp is None else tcp.connection_sessions
                    ),
                    "tcp_client_disconnects": (
                        0 if tcp is None else tcp.client_disconnects
                    ),
                    "tcp_records_sent": 0 if tcp is None else tcp.records_sent,
                    "tcp_last_sent_sequence": (
                        None if tcp is None else tcp.last_sent_sequence
                    ),
                    "tcp_last_send_age_ms": (
                        None
                        if tcp_last_send_age_s is None
                        else tcp_last_send_age_s * 1000.0
                    ),
                    "tcp_last_disconnect_age_ms": (
                        None
                        if tcp_last_disconnect_age_s is None
                        else tcp_last_disconnect_age_s * 1000.0
                    ),
                    "tcp_last_disconnect_reason": (
                        "metric TCP disabled"
                        if tcp is None
                        else tcp.last_disconnect_reason
                    ),
                }
                imu_socket.sendto(
                    json.dumps(packet, separators=(",", ":")).encode("utf-8"),
                    (args.client_ip, args.imu_port),
                )
                last_imu_send = now

            if now - last_report >= 1.0:
                centre = "invalid" if latest_centre is None else f"{latest_centre:.3f}m"
                status = (
                    f"video_frames={video_frames} valid_depth={latest_valid:.1f}% "
                    f"centre={centre} accel={'yes' if accel else 'no'} "
                    f"gyro={'yes' if gyro else 'no'}"
                )
                status += (
                    " capture_age="
                    f"{_format_age_s(_monotonic_age_s(progress_now_ns, last_video_monotonic_ns))}"
                    " frameset_age="
                    f"{_format_age_s(_monotonic_age_s(progress_now_ns, last_frameset_monotonic_ns))}"
                    " depth_age="
                    f"{_format_age_s(_monotonic_age_s(progress_now_ns, last_depth_monotonic_ns))}"
                    " motion_age="
                    f"{_format_age_s(_monotonic_age_s(progress_now_ns, last_motion_monotonic_ns))}"
                )
                if not args.rgbd_only:
                    status += (
                        f" ir_left_frames={ir_left_frames_seen} ir_left_age="
                        f"{_format_age_s(_monotonic_age_s(progress_now_ns, last_ir_left_monotonic_ns))}"
                        f" ir_right_frames={ir_right_frames_seen} ir_right_age="
                        f"{_format_age_s(_monotonic_age_s(progress_now_ns, last_ir_right_monotonic_ns))}"
                    )
                if metric_server is not None:
                    tcp = metric_server.diagnostics()
                    status += (
                        f" tcp_client={'connected' if tcp.client_connected else 'none'}"
                        f" tcp_sessions={tcp.connection_sessions}"
                        f" tcp_disconnects={tcp.client_disconnects}"
                        f" tcp_records={tcp.records_sent}"
                        " tcp_send_age="
                        f"{_format_age_s(_monotonic_age_s(progress_now_ns, tcp.last_send_monotonic_ns))}"
                    )
                if args.paired_color:
                    skew = (
                        "invalid"
                        if pair_skew_ms is None
                        else f"{pair_skew_ms:.3f}ms"
                    )
                    status += (
                        f" paired_color=yes pair_skew={skew} "
                        f"pair_drops={paired_frames_dropped} "
                        f"pair_failure_streak={consecutive_pair_failures} "
                        f"capture_session_id={capture_session_id}"
                    )
                    if last_pair_error:
                        status += f" last_pair_error={last_pair_error!r}"
                print(status, flush=True)
                last_report = now
    except KeyboardInterrupt:
        print("Interrupted; stopping RealSense suite.")
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        if metric_server is not None:
            try:
                metric_server.stop()
            except Exception as exc:
                print(f"Warning: metric-depth TCP stop failed: {exc}", file=sys.stderr)
        if rs_started:
            try:
                rs_pipeline.stop()
            except Exception as exc:
                print(f"Warning: RealSense stop failed: {exc}", file=sys.stderr)
        for sender in video_senders:
            try:
                sender.stop()
            except Exception as exc:
                print(f"Warning: {sender.name} stop failed: {exc}", file=sys.stderr)
        imu_socket.close()
        print(
            "RealSense suite stopped; video_hub_pc4 was not stopped or modified."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream D435i depth, stereo IR, and IMU from the G1 Jetson",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--client-ip", default=DEFAULT_CLIENT_IP)
    parser.add_argument("--serial", default=DEFAULT_SERIAL)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--accel-rate",
        type=int,
        default=200,
        help="accelerometer sample rate supported by the tested G1 D435i",
    )
    parser.add_argument("--gyro-rate", type=int, default=200)
    parser.add_argument("--imu-send-rate", type=float, default=50.0)
    parser.add_argument(
        "--video-startup-timeout-s",
        type=float,
        default=DEFAULT_VIDEO_STARTUP_TIMEOUT_S,
        help=(
            "fail closed if no complete depth/video frame is accepted after "
            "the RealSense pipeline starts"
        ),
    )
    parser.add_argument(
        "--video-stall-timeout-s",
        type=float,
        default=DEFAULT_VIDEO_STALL_TIMEOUT_S,
        help=(
            "fail closed if complete depth/video capture stops progressing; "
            "motion-only progress is reported but does not mask a video stall"
        ),
    )
    parser.add_argument("--depth-port", type=int, default=DEFAULT_DEPTH_PORT)
    parser.add_argument("--ir-port", type=int, default=DEFAULT_IR_PORT)
    parser.add_argument("--imu-port", type=int, default=DEFAULT_IMU_PORT)
    parser.add_argument(
        "--metric-depth-bind",
        default="0.0.0.0",
        help="address for the passive metric-depth TCP server",
    )
    parser.add_argument(
        "--metric-depth-port", type=int, default=DEFAULT_METRIC_DEPTH_PORT
    )
    parser.add_argument(
        "--metric-depth-rate",
        type=float,
        default=5.0,
        help="maximum raw metric-depth publication rate",
    )
    parser.add_argument(
        "--metric-depth-write-timeout-s",
        type=float,
        default=2.0,
        help="finite TCP client write timeout before reconnecting",
    )
    parser.add_argument(
        "--metric-depth-compression",
        type=int,
        default=1,
        help="zlib compression level for raw Z16 frames (0-9)",
    )
    parser.add_argument(
        "--no-metric-depth-tcp",
        action="store_true",
        help="disable the raw metric-depth TCP output",
    )
    parser.add_argument(
        "--color-calibration-width",
        type=int,
        default=1280,
        help="stock RGB width whose intrinsics are sent with depth",
    )
    parser.add_argument("--color-calibration-height", type=int, default=720)
    parser.add_argument("--color-calibration-fps", type=int, default=30)
    parser.add_argument(
        "--paired-color",
        action="store_true",
        help=(
            "opt in to same-frameset native Z16 + depth-aligned D435i BGR8 "
            "over lossless G1D2 TCP; never stops or modifies video_hub_pc4 "
            "and creates no RGB UDP"
        ),
    )
    parser.add_argument(
        "--paired-color-ack",
        default="",
        metavar="TOKEN",
        help="exact acknowledgement required by --paired-color",
    )
    parser.add_argument(
        "--paired-color-width",
        type=int,
        default=None,
        help="active BGR8 width; defaults to --width",
    )
    parser.add_argument(
        "--paired-color-height",
        type=int,
        default=None,
        help="active BGR8 height; defaults to --height",
    )
    parser.add_argument(
        "--paired-color-fps",
        type=int,
        default=None,
        help="active BGR8 frame rate; defaults to --fps",
    )
    parser.add_argument(
        "--paired-color-max-skew-ms",
        "--max-pair-skew-ms",
        dest="paired_color_max_skew_ms",
        type=float,
        default=20.0,
        help="maximum finite depth/color sensor-timestamp skew in one frameset",
    )
    parser.add_argument(
        "--paired-color-max-consecutive-failures",
        type=int,
        default=10,
        help=(
            "drop invalid aligned/timestamp pairs but stop after this many "
            "consecutive failures"
        ),
    )
    parser.add_argument("--max-depth", type=float, default=6.0, metavar="METRES")
    parser.add_argument("--depth-bitrate", type=int, default=2_000_000)
    parser.add_argument(
        "--no-depth-preview",
        action="store_true",
        help=(
            "skip colorizing, H.264-encoding, and sending visualization-only "
            "depth RTP on UDP 5602; metric TCP remains enabled"
        ),
    )
    parser.add_argument("--ir-bitrate", type=int, default=2_000_000)
    parser.add_argument(
        "--rgbd-only",
        action="store_true",
        help=(
            "keep Z16/TCP metric depth and IMU but skip viewer-only stereo IR; "
            "use when the device exposes packed Y8I instead of a resolvable Y8 pair"
        ),
    )
    parser.add_argument("--list-profiles", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate dependencies/encoders without opening the camera",
    )
    return parser


def _validate_arguments(args: argparse.Namespace) -> None:
    paired_width, paired_height, paired_fps = _paired_color_profile(args)
    numeric_positive = (
        args.width,
        args.height,
        args.fps,
        args.accel_rate,
        args.gyro_rate,
        args.imu_send_rate,
        args.max_depth,
        args.depth_bitrate,
        args.ir_bitrate,
        args.metric_depth_rate,
        args.color_calibration_width,
        args.color_calibration_height,
        args.color_calibration_fps,
        paired_width,
        paired_height,
        paired_fps,
    )
    if any(value <= 0 for value in numeric_positive):
        raise SystemExit("dimensions, rates, depth range, and bitrates must be positive")
    finite_positive_options = (
        ("--metric-depth-write-timeout-s", args.metric_depth_write_timeout_s),
        ("--video-startup-timeout-s", args.video_startup_timeout_s),
        ("--video-stall-timeout-s", args.video_stall_timeout_s),
    )
    for name, value in finite_positive_options:
        if not math.isfinite(value) or value <= 0.0:
            raise SystemExit(f"{name} must be finite and positive")
    for name in ("depth_port", "ir_port", "imu_port", "metric_depth_port"):
        if not 1 <= getattr(args, name) <= 65535:
            raise SystemExit(
                f"--{name.replace('_', '-')} must be between 1 and 65535"
            )
    if len({args.depth_port, args.ir_port, args.imu_port}) != 3:
        raise SystemExit("depth, IR, and IMU ports must be distinct")
    if not 0 <= args.metric_depth_compression <= 9:
        raise SystemExit("--metric-depth-compression must be between 0 and 9")
    if (
        not math.isfinite(args.paired_color_max_skew_ms)
        or args.paired_color_max_skew_ms < 0.0
    ):
        raise SystemExit("--paired-color-max-skew-ms must be finite and non-negative")
    if isinstance(args.paired_color_max_consecutive_failures, bool) or not (
        1 <= args.paired_color_max_consecutive_failures <= 300
    ):
        raise SystemExit(
            "--paired-color-max-consecutive-failures must be in [1, 300]"
        )
    if args.paired_color:
        if args.paired_color_ack != PAIRED_COLOR_ACK_TOKEN:
            raise SystemExit(
                "--paired-color refused: pass --paired-color-ack "
                f"{PAIRED_COLOR_ACK_TOKEN}"
            )
        if args.no_metric_depth_tcp:
            raise SystemExit(
                "--paired-color requires metric TCP; remove --no-metric-depth-tcp"
            )


def main() -> int:
    args = build_parser().parse_args()
    _validate_arguments(args)
    try:
        run(args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
