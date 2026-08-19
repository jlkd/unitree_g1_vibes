#!/usr/bin/env python3
"""Passive RGB dataset capture from the G1 stock camera multicast.

The saved image is the clean decoded camera frame.  The status text shown in
the preview is never written into the dataset.  This program imports no
Unitree SDK, DDS, locomotion, arm, hand, or LiDAR code.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

import rgb_depth_viewer as camera


SCENARIO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture clean YOLO training images from the G1 RGB stream",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iface", default=camera.DEFAULT_IFACE)
    parser.add_argument("--rgb-group", default=camera.DEFAULT_RGB_GROUP)
    parser.add_argument("--rgb-port", type=int, default=camera.DEFAULT_RGB_PORT)
    parser.add_argument(
        "--scenario",
        default="single_clear",
        help="short dataset scenario label, such as single_clear or occluded",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/water_bottle/raw"),
        help="root directory under which a timestamped session is created",
    )
    parser.add_argument("--notes", default="", help="free-form session notes stored in metadata")
    parser.add_argument(
        "--every",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="automatically save at this interval; zero enables manual capture only",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="check dependencies and interface without opening the RGB stream",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not 1 <= args.rgb_port <= 65535:
        raise SystemExit("--rgb-port must be between 1 and 65535")
    if args.every < 0:
        raise SystemExit("--every must be zero or positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be between 1 and 100")
    if not SCENARIO_PATTERN.fullmatch(args.scenario):
        raise SystemExit("--scenario may contain only letters, numbers, underscores, and hyphens")


def run(args: argparse.Namespace) -> int:
    cv2, np, Gst = camera._load_dependencies()
    Gst.init(None)
    camera._require_gstreamer_elements(
        Gst,
        ("udpsrc", "queue", "rtph264depay", "avdec_h264", "videoconvert", "appsink"),
    )
    camera._validate_interface(args.iface)
    if args.validate_only:
        print(f"Validated RGB capture dependencies and interface {args.iface}.")
        print("No camera stream, dataset file, DDS, or robot-control interface was opened.")
        return 0

    session_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    session_dir = args.output.expanduser().resolve() / args.scenario / session_stamp
    images_dir = session_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    metadata_path = session_dir / "captures.jsonl"
    session_path = session_dir / "session.json"
    session = {
        "schema_version": 1,
        "source": "Unitree video_hub_pc4 RGB multicast",
        "interface": args.iface,
        "rgb_group": args.rgb_group,
        "rgb_port": args.rgb_port,
        "scenario": args.scenario,
        "notes": args.notes,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "image_format": "jpeg",
        "jpeg_quality": args.jpeg_quality,
        "automatic_interval_s": args.every,
    }
    session_path.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")

    rgb = camera.StreamState(
        "RGB — Unitree video_hub_pc4",
        camera._rgb_description(args.iface, args.rgb_group, args.rgb_port),
    )
    rgb.start(Gst)
    if rgb.error:
        raise RuntimeError(f"Unable to start RGB stream: {rgb.error}")

    print(f"Dataset session: {session_dir}")
    print("Space/S: save clean frame · Q/Esc: finish")
    saved = 0
    last_auto_save = time.monotonic()
    last_saved_source_frame = -1

    try:
        with metadata_path.open("a", encoding="utf-8", buffering=1) as metadata:
            while True:
                rgb.poll_bus(Gst)
                rgb.pull(Gst, np)
                if rgb.error:
                    raise RuntimeError(f"RGB stream stopped: {rgb.error}")

                preview = camera._display_frame(rgb, cv2, np, 640, 480)
                cv2.putText(
                    preview,
                    f"Scenario: {args.scenario}  saved: {saved}  Space/S save  Q/Esc quit",
                    (12, max(60, preview.shape[0] - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (80, 255, 80),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("G1 RGB Dataset Capture", preview)
                key = cv2.waitKey(5) & 0xFF

                now = time.monotonic()
                manual_save = key in (ord("s"), ord("S"), 32)
                auto_save = args.every > 0 and now - last_auto_save >= args.every
                if (manual_save or auto_save) and rgb.frame is not None:
                    if rgb.frames != last_saved_source_frame:
                        saved += 1
                        filename = f"rgb_{saved:06d}.jpg"
                        image_path = images_dir / filename
                        clean_frame = rgb.frame.copy()
                        ok = cv2.imwrite(
                            str(image_path),
                            clean_frame,
                            (cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality),
                        )
                        if not ok:
                            raise RuntimeError(f"OpenCV failed to write {image_path}")
                        record = {
                            "sequence": saved,
                            "filename": f"images/{filename}",
                            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                            "source_frame": rgb.frames,
                            "width": int(clean_frame.shape[1]),
                            "height": int(clean_frame.shape[0]),
                            "scenario": args.scenario,
                        }
                        metadata.write(json.dumps(record, separators=(",", ":")) + "\n")
                        last_saved_source_frame = rgb.frames
                        print(f"Saved {image_path}")
                    last_auto_save = now

                if key in (ord("q"), ord("Q"), 27):
                    break
    except KeyboardInterrupt:
        print("Interrupted; finishing capture session.")
    finally:
        rgb.stop(Gst)
        cv2.destroyAllWindows()

    print(f"Capture complete: {saved} images in {session_dir}")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)
    try:
        return run(args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
