#!/usr/bin/env python3
"""Passive RGB and depth viewer for the Unitree G1 laptop.

RGB is received from Unitree's existing ``video_hub_pc4`` multicast stream.
Depth is received independently from ``jetson_depth_stream.py``.  Either
window remains useful when the other source is absent or fails.

This module intentionally imports no Unitree SDK, DDS, locomotion, arm, hand,
LiDAR, or robot-control code.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence


DEFAULT_IFACE = "eno2"
DEFAULT_RGB_GROUP = "230.1.1.1"
DEFAULT_RGB_PORT = 1720
DEFAULT_DEPTH_PORT = 5602


def _load_dependencies() -> tuple[Any, Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy and OpenCV are required on the laptop") from exc

    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "GStreamer Python bindings are unavailable; install python3-gi and "
            "gir1.2-gst-plugins-base-1.0"
        ) from exc

    return cv2, np, Gst


def _require_gstreamer_elements(gst: Any, names: Sequence[str]) -> None:
    missing = [name for name in names if gst.ElementFactory.find(name) is None]
    if missing:
        raise RuntimeError("Missing GStreamer elements: " + ", ".join(missing))


def _rgb_description(interface: str, group: str, port: int) -> str:
    return (
        f"udpsrc address={group} port={port} multicast-iface={interface} "
        "auto-multicast=true "
        'caps="application/x-rtp,media=video,encoding-name=H264,'
        'payload=96,clock-rate=90000" ! '
        "rtph264depay ! avdec_h264 ! videoconvert ! "
        "queue max-size-buffers=2 leaky=downstream ! "
        "video/x-raw,format=BGR ! "
        "appsink name=sink emit-signals=false sync=false drop=true max-buffers=1"
    )


def _depth_description(port: int) -> str:
    return (
        f"udpsrc port={port} "
        'caps="application/x-rtp,media=video,encoding-name=H264,'
        'payload=97,clock-rate=90000" ! '
        "rtph264depay ! avdec_h264 ! videoconvert ! "
        "queue max-size-buffers=2 leaky=downstream ! "
        "video/x-raw,format=BGR ! "
        "appsink name=sink emit-signals=false sync=false drop=true max-buffers=1"
    )


@dataclass
class StreamState:
    label: str
    description: str
    pipeline: Optional[Any] = None
    sink: Optional[Any] = None
    bus: Optional[Any] = None
    frame: Optional[Any] = None
    frame_time: float = 0.0
    frames: int = 0
    started_at: float = 0.0
    error: Optional[str] = None

    def start(self, gst: Any) -> None:
        try:
            self.pipeline = gst.parse_launch(self.description)
            self.sink = self.pipeline.get_by_name("sink")
            if self.sink is None:
                raise RuntimeError("pipeline did not create its appsink")
            self.bus = self.pipeline.get_bus()
            result = self.pipeline.set_state(gst.State.PLAYING)
            if result == gst.StateChangeReturn.FAILURE:
                raise RuntimeError("pipeline failed to enter PLAYING state")
            self.started_at = time.monotonic()
        except Exception as exc:
            self.error = str(exc)
            self.stop(gst)

    def poll_bus(self, gst: Any) -> None:
        if self.bus is None or self.error is not None:
            return
        message = self.bus.pop_filtered(gst.MessageType.ERROR | gst.MessageType.EOS)
        if message is None:
            return
        if message.type == gst.MessageType.ERROR:
            error, debug = message.parse_error()
            self.error = f"{error}; {debug or 'no debug details'}"
        else:
            self.error = "unexpected end-of-stream"
        self.stop(gst, preserve_error=True)

    def pull(self, gst: Any, np: Any) -> None:
        if self.sink is None or self.error is not None:
            return
        sample = self.sink.emit("try-pull-sample", 0)
        if sample is None:
            return
        try:
            caps = sample.get_caps().get_structure(0)
            width = int(caps.get_value("width"))
            height = int(caps.get_value("height"))
            buffer = sample.get_buffer()
            raw = buffer.extract_dup(0, buffer.get_size())
            image = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            self.frame = image.copy()
            self.frame_time = time.monotonic()
            self.frames += 1
        except Exception as exc:
            self.error = f"frame decode failed: {exc}"
            self.stop(gst, preserve_error=True)

    def fps(self) -> float:
        elapsed = time.monotonic() - self.started_at
        return self.frames / elapsed if elapsed > 0 and self.frames else 0.0

    def stop(self, gst: Any, preserve_error: bool = False) -> None:
        saved_error = self.error
        if self.pipeline is not None:
            try:
                self.pipeline.set_state(gst.State.NULL)
            except Exception:
                pass
        self.pipeline = None
        self.sink = None
        self.bus = None
        if preserve_error:
            self.error = saved_error


def _placeholder(cv2: Any, np: Any, label: str, status: str, width: int, height: int) -> Any:
    image = np.full((height, width, 3), 48, dtype=np.uint8)
    cv2.putText(
        image,
        label,
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    lines = [status[index : index + 72] for index in range(0, max(len(status), 1), 72)]
    for index, line in enumerate(lines[:6]):
        cv2.putText(
            image,
            line,
            (24, 100 + 34 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (170, 190, 210),
            1,
            cv2.LINE_AA,
        )
    return image


def _display_frame(
    state: StreamState,
    cv2: Any,
    np: Any,
    width: int,
    height: int,
) -> Any:
    if state.frame is None:
        status = "Error: " + state.error if state.error else "Waiting for stream..."
        return _placeholder(cv2, np, state.label, status, width, height)

    image = state.frame.copy()
    age = time.monotonic() - state.frame_time
    status = f"{state.label}  {state.fps():.1f} FPS"
    colour = (255, 255, 255)
    if state.error:
        status += "  stopped: " + state.error
        colour = (80, 80, 255)
    elif age > 2.0:
        status += f"  stale {age:.1f}s"
        colour = (0, 180, 255)
    cv2.putText(
        image,
        status[:100],
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        colour,
        2,
        cv2.LINE_AA,
    )
    return image


def _validate_interface(interface: str) -> None:
    try:
        socket.if_nametoindex(interface)
    except OSError as exc:
        raise RuntimeError(f"Network interface {interface!r} does not exist") from exc


def run(args: argparse.Namespace) -> None:
    cv2, np, Gst = _load_dependencies()
    Gst.init(None)
    _require_gstreamer_elements(
        Gst,
        ("udpsrc", "queue", "rtph264depay", "avdec_h264", "videoconvert", "appsink"),
    )
    _validate_interface(args.iface)

    rgb = StreamState(
        "RGB (Unitree video_hub_pc4)",
        _rgb_description(args.iface, args.rgb_group, args.rgb_port),
    )
    depth = StreamState(
        "Depth (D435i visualisation)",
        _depth_description(args.depth_port),
    )

    streams = []
    if not args.no_rgb:
        streams.append(rgb)
    if not args.no_depth:
        streams.append(depth)
    if not streams:
        raise RuntimeError("Both streams were disabled")

    if args.validate_only:
        for stream in streams:
            pipeline = Gst.parse_launch(stream.description)
            if pipeline.get_by_name("sink") is None:
                raise RuntimeError(f"{stream.label}: appsink was not created")
            pipeline.set_state(Gst.State.NULL)
            print(f"Validated: {stream.label}")
        print("No network streams or robot-control interfaces were opened.")
        return

    operstate_path = f"/sys/class/net/{args.iface}/operstate"
    try:
        with open(operstate_path, "r", encoding="utf-8") as handle:
            if handle.read().strip() != "up":
                print(
                    f"Warning: {args.iface} is not up; windows will wait for streams.",
                    file=sys.stderr,
                )
    except OSError:
        pass

    for stream in streams:
        stream.start(Gst)

    try:
        while True:
            for stream in streams:
                stream.poll_bus(Gst)
                stream.pull(Gst, np)

            if not args.no_rgb:
                cv2.imshow(
                    "G1 RGB",
                    _display_frame(rgb, cv2, np, args.width, args.height),
                )
            if not args.no_depth:
                cv2.imshow(
                    "G1 Depth",
                    _display_frame(depth, cv2, np, args.width, args.height),
                )

            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q")):
                break
    except KeyboardInterrupt:
        print("Interrupted; closing viewer.")
    finally:
        for stream in streams:
            stream.stop(Gst, preserve_error=True)
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Passive Unitree G1 RGB and depth viewer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iface", default=DEFAULT_IFACE, help="robot-facing NIC")
    parser.add_argument("--rgb-group", default=DEFAULT_RGB_GROUP)
    parser.add_argument("--rgb-port", type=int, default=DEFAULT_RGB_PORT)
    parser.add_argument("--depth-port", type=int, default=DEFAULT_DEPTH_PORT)
    parser.add_argument("--width", type=int, default=640, help="waiting-window width")
    parser.add_argument("--height", type=int, default=480, help="waiting-window height")
    parser.add_argument("--no-rgb", action="store_true", help="disable the RGB window")
    parser.add_argument("--no-depth", action="store_true", help="disable the depth window")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="parse pipelines and check plugins without opening network streams",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for name in ("rgb_port", "depth_port"):
        value = getattr(args, name)
        if not 1 <= value <= 65535:
            raise SystemExit(f"{name.replace('_', '-')} must be between 1 and 65535")
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("width and height must be positive")
    try:
        run(args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
