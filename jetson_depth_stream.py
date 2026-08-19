#!/usr/bin/env python3
"""Depth-only RealSense sender for the Unitree G1 perception computer.

This script is intended to run on the Jetson at ``192.168.123.164``.  It
opens only the D435i depth sensor, converts Z16 depth into a colour-mapped
viewer image, and sends that image to the laptop as RTP/H.264 payload 97.

It deliberately does not request the colour stream.  Unitree's
``video_hub_pc4`` service can therefore remain responsible for RGB while we
test whether librealsense can use the free depth interface concurrently.

The transmitted image is for visualisation only.  H.264 encoding discards
the original 16-bit metric depth values; distance statistics printed here
are calculated from Z16 before colourisation and encoding.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from typing import Any, Optional, Sequence


DEFAULT_SERIAL = "346522073096"
DEFAULT_CLIENT_IP = "192.168.123.222"
DEFAULT_PORT = 5602


def _load_dependencies() -> tuple[Any, Any, Any, Any]:
    """Import Jetson-only dependencies after argument parsing."""

    try:
        import cv2
        import numpy as np
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python dependency. Activate ~/venvs/realsense-g1 and "
            "install pyrealsense2==2.55.1.6486; NumPy/OpenCV/GI should come "
            "from the Jetson system-site packages."
        ) from exc

    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst, GstApp
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "GStreamer Python bindings are unavailable. The isolated venv "
            "must be created with --system-site-packages."
        ) from exc

    return cv2, np, rs, (Gst, GstApp)


def _require_gstreamer_elements(gst: Any, names: Sequence[str]) -> None:
    missing = [name for name in names if gst.ElementFactory.find(name) is None]
    if missing:
        raise RuntimeError("Missing GStreamer elements: " + ", ".join(missing))


def _device_info(device: Any, rs: Any, field: Any, fallback: str = "unknown") -> str:
    try:
        if device.supports(field):
            return str(device.get_info(field))
    except Exception:
        pass
    return fallback


def _find_device(context: Any, rs: Any, serial: str) -> Any:
    devices = context.query_devices()
    for device in devices:
        current = _device_info(device, rs, rs.camera_info.serial_number, "")
        if current == serial:
            return device
    found = [
        _device_info(device, rs, rs.camera_info.serial_number, "unknown")
        for device in devices
    ]
    raise RuntimeError(
        f"D435i serial {serial} was not found; detected serials: {found or 'none'}"
    )


def _build_rtp_pipeline(
    gst: Any,
    client_ip: str,
    port: int,
    width: int,
    height: int,
    fps: int,
    bitrate: int,
) -> tuple[Any, Any, Any]:
    _require_gstreamer_elements(
        gst,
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

    caps = f"video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1"
    description = (
        f"appsrc name=depth_src is-live=true do-timestamp=true block=false "
        f"format=time caps={caps} ! "
        "queue max-size-buffers=2 leaky=downstream ! "
        "videoconvert ! nvvidconv ! "
        f"nvv4l2h264enc bitrate={bitrate} insert-sps-pps=true idrinterval={fps} ! "
        "rtph264pay config-interval=1 pt=97 ! "
        f"udpsink host={client_ip} port={port} sync=false async=false"
    )
    pipeline = gst.parse_launch(description)
    source = pipeline.get_by_name("depth_src")
    if source is None:
        raise RuntimeError("GStreamer did not create the depth appsrc")
    return pipeline, source, pipeline.get_bus()


def _raise_for_bus_error(bus: Any, gst: Any) -> None:
    message = bus.pop_filtered(gst.MessageType.ERROR | gst.MessageType.EOS)
    if message is None:
        return
    if message.type == gst.MessageType.ERROR:
        error, debug = message.parse_error()
        raise RuntimeError(f"GStreamer error: {error}; {debug or 'no debug details'}")
    raise RuntimeError("GStreamer pipeline reached unexpected end-of-stream")


def _centre_distance(depth: Any, depth_scale: float, np: Any) -> Optional[float]:
    height, width = depth.shape
    y, x = height // 2, width // 2
    patch = depth[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
    valid = patch[patch > 0]
    if valid.size == 0:
        return None
    return float(np.median(valid)) * depth_scale


def run(args: argparse.Namespace) -> None:
    cv2, np, rs, gst_modules = _load_dependencies()
    Gst, _GstApp = gst_modules
    Gst.init(None)

    gst_pipeline, source, bus = _build_rtp_pipeline(
        Gst,
        args.client_ip,
        args.port,
        args.width,
        args.height,
        args.fps,
        args.bitrate,
    )

    context = rs.context()
    device = _find_device(context, rs, args.serial)
    print("RealSense model:", _device_info(device, rs, rs.camera_info.name))
    print("Serial:", _device_info(device, rs, rs.camera_info.serial_number))
    print("Firmware:", _device_info(device, rs, rs.camera_info.firmware_version))

    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(
        rs.stream.depth,
        args.width,
        args.height,
        rs.format.z16,
        args.fps,
    )

    rs_pipeline = rs.pipeline(context)
    rs_started = False
    gst_started = False
    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    duration = Gst.util_uint64_scale_int(1, Gst.SECOND, args.fps)
    temporal_filter = rs.temporal_filter()

    try:
        profile = rs_pipeline.start(config)
        rs_started = True
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
        print(f"Depth scale: {depth_scale:.9f} m/unit")

        state_change = gst_pipeline.set_state(Gst.State.PLAYING)
        if state_change == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("GStreamer failed to enter PLAYING state")
        gst_started = True

        print(
            f"Depth viewer stream: {args.width}x{args.height}@{args.fps} -> "
            f"{args.client_ip}:{args.port} RTP/H.264 payload 97"
        )
        print("video_hub_pc4 was not stopped; only the depth stream was requested.")

        frames_seen = 0
        stats_started = time.monotonic()
        last_report = stats_started
        latest_valid_pct = 0.0
        latest_centre: Optional[float] = None

        while not stop_requested:
            _raise_for_bus_error(bus, Gst)
            try:
                frames = rs_pipeline.wait_for_frames(2000)
            except RuntimeError as exc:
                raise RuntimeError(f"Timed out waiting for a depth frame: {exc}") from exc

            depth_frame = frames.get_depth_frame()
            if not depth_frame:
                continue
            filtered = temporal_filter.process(depth_frame)
            depth16 = np.asanyarray(filtered.get_data())
            if depth16.shape != (args.height, args.width):
                raise RuntimeError(f"Unexpected depth shape: {depth16.shape}")

            valid_mask = depth16 > 0
            latest_valid_pct = float(valid_mask.mean() * 100.0)
            latest_centre = _centre_distance(depth16, depth_scale, np)

            max_units = max(1.0, args.max_depth / depth_scale)
            depth8 = np.clip(depth16, 0, max_units)
            depth8 = cv2.convertScaleAbs(depth8, alpha=255.0 / max_units)
            depth_bgr = cv2.applyColorMap(depth8, cv2.COLORMAP_TURBO)
            depth_bgr[~valid_mask] = 0

            buffer = Gst.Buffer.new_allocate(None, depth_bgr.nbytes, None)
            buffer.fill(0, depth_bgr.tobytes())
            buffer.duration = duration
            flow = source.emit("push-buffer", buffer)
            if flow != Gst.FlowReturn.OK:
                raise RuntimeError(f"GStreamer push-buffer failed: {flow}")

            frames_seen += 1
            now = time.monotonic()
            if now - last_report >= 1.0:
                fps = frames_seen / max(now - stats_started, 1e-6)
                centre_text = (
                    f"{latest_centre:.3f} m" if latest_centre is not None else "invalid"
                )
                print(
                    f"fps={fps:5.1f}  valid_depth={latest_valid_pct:5.1f}%  "
                    f"centre={centre_text}",
                    flush=True,
                )
                last_report = now

    except KeyboardInterrupt:
        print("Interrupted; stopping depth stream.")
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        if rs_started:
            try:
                rs_pipeline.stop()
            except Exception as exc:
                print(f"Warning: RealSense stop failed: {exc}", file=sys.stderr)
        try:
            source.emit("end-of-stream")
        except Exception:
            pass
        if gst_started:
            try:
                gst_pipeline.get_state(Gst.SECOND // 2)
            except Exception:
                pass
        gst_pipeline.set_state(Gst.State.NULL)
        print("Depth sender stopped; Unitree RGB service was not modified.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream D435i depth-only visualisation from the G1 Jetson",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--client-ip", default=DEFAULT_CLIENT_IP)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--serial", default=DEFAULT_SERIAL)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--max-depth",
        type=float,
        default=6.0,
        metavar="METRES",
        help="far distance represented by the colour map",
    )
    parser.add_argument("--bitrate", type=int, default=2_000_000, help="H.264 bitrate")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        raise SystemExit("width, height and fps must be positive")
    if args.max_depth <= 0 or args.bitrate <= 0:
        raise SystemExit("max-depth and bitrate must be positive")
    if not 1 <= args.port <= 65535:
        raise SystemExit("port must be between 1 and 65535")
    try:
        run(args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
