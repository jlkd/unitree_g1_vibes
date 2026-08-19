#!/usr/bin/env python3
"""Passive live probe for the continuous follower's fused collision guard.

This tool creates only ROS subscriptions, TF lookups and a Nav2 action client
handle that is never used.  It does not import a Unitree SDK module, acquire a
command-owner lock, change FSM, create a command publisher, or call locomotion.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import g1_continuous_path_follower as follower


ACKNOWLEDGEMENT = "I_ACKNOWLEDGE_PASSIVE_FUSED_COLLISION_GUARD_PROBE"
DEFAULT_REPORT_ROOT = Path(
    "/home/jykd/g1_nav2_ws/reports/fused_collision_guard_probe"
)


def _default_output() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return DEFAULT_REPORT_ROOT / f"probe_{stamp}_pid{os.getpid()}.json"


def _write_new(path: Path, document: dict) -> None:
    path = path.expanduser().resolve(strict=False)
    if path.suffix.lower() != ".json":
        raise ValueError("--output must end in .json")
    if path != DEFAULT_REPORT_ROOT and DEFAULT_REPORT_ROOT not in path.parents:
        raise ValueError(f"--output must remain under {DEFAULT_REPORT_ROOT}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--vx", type=float, default=0.20)
    parser.add_argument("--omega", type=float, default=0.0)
    parser.add_argument("--previous-vx", type=float, default=0.0)
    parser.add_argument("--previous-omega", type=float, default=0.0)
    parser.add_argument("--sample-hz", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--ack", default="")
    return parser


def _validated(args: argparse.Namespace) -> tuple[float, float, float, float, float]:
    values = (
        float(args.duration),
        float(args.vx),
        float(args.omega),
        float(args.previous_vx),
        float(args.previous_omega),
        float(args.sample_hz),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("probe arguments must be finite")
    if not 1.0 <= args.duration <= 300.0:
        raise ValueError("--duration must be from 1 through 300 seconds")
    if not 1.0 <= args.sample_hz <= 20.0:
        raise ValueError("--sample-hz must be from 1 through 20 Hz")
    if abs(args.vx) > 0.25 or abs(args.previous_vx) > 0.25:
        raise ValueError("hypothetical |vx| must not exceed 0.25 m/s")
    if abs(args.omega) > 0.50 or abs(args.previous_omega) > 0.50:
        raise ValueError("hypothetical |omega| must not exceed 0.50 rad/s")
    return values[:5]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        duration, vx, omega, previous_vx, previous_omega = _validated(args)
        if args.ack != ACKNOWLEDGEMENT:
            raise ValueError(f"--ack must be exactly: {ACKNOWLEDGEMENT}")
        output = (args.output or _default_output()).expanduser().resolve(strict=False)
        if output.exists():
            raise FileExistsError(f"refusing existing report: {output}")
    except (ValueError, FileExistsError) as error:
        print(f"[REFUSED] {error}")
        return 2

    try:
        follower._configure_local_ros_environment()
    except follower.SafetyAbort as error:
        print(f"[REFUSED] {error}")
        print(
            "Run through ./run_collision_guard_probe_clean_env.sh so the "
            "passive probe joins the dashboard's localhost ROS domain 99."
        )
        return 2
    source = None
    started = time.monotonic()
    document = {
        "schema_version": 1,
        "scope": "passive_fused_collision_guard_probe",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "ended_at_utc": None,
        "hypothetical_command": {
            "vx_mps": vx,
            "omega_rad_s": omega,
            "previous_vx_mps": previous_vx,
            "previous_omega_rad_s": previous_omega,
        },
        "robot_commands_created": False,
        "unitree_sdk_initialized": False,
        "status": "running",
        "samples": [],
        "counts": {"CLEAR": 0, "BLOCKED": 0, "UNKNOWN": 0},
    }
    exit_code = 0
    try:
        source = follower.NavigationSource((0.0, 0.0, 0.0))
        period = 1.0 / args.sample_hz
        next_sample = started
        deadline = started + duration
        while time.monotonic() < deadline:
            source.poll(min(0.05, max(0.0, next_sample - time.monotonic())))
            now = time.monotonic()
            if now + 1.0e-9 < next_sample:
                continue
            try:
                metadata = source.collision_guard(
                    now, vx, omega, previous_vx, previous_omega
                )
            except follower.SafetyAbort:
                metadata = dict(source.last_collision_guard)
            state = str(metadata.get("state", "UNKNOWN"))
            if state not in document["counts"]:
                state = "UNKNOWN"
            document["counts"][state] += 1
            document["samples"].append(
                {"elapsed_s": now - started, **metadata}
            )
            print(
                f"{now - started:6.2f}s {state:7s} "
                f"{metadata.get('reason', 'no detail')}"
            )
            next_sample += period
    except KeyboardInterrupt:
        document["interrupted"] = True
        document["status"] = "interrupted"
        exit_code = 130
    except Exception as error:
        document["status"] = "error"
        document["error"] = str(error)
        print(f"[ERROR] {error}")
        exit_code = 3
    finally:
        if source is not None:
            source.close()
        document["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        if document["status"] == "running":
            document["status"] = "completed"
        try:
            _write_new(output, document)
            print(f"Report: {output}")
        except (OSError, ValueError, FileExistsError) as error:
            print(f"[REPORT ERROR] {error}")
            return 3
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
