#!/usr/bin/env python3
"""Dry-run-first, bounded left-turn smoke test for the Unitree G1.

This tool has no mode-transition path.  It permits execution only when the
robot already reports the locally verified locomotion controller (FSM 501) in
its static submode (fsm_mode 0).  Motion is yaw-only, left/counter-clockwise,
and limited to 0.18 rad/s for at most one second.  Each request has a 250 ms
firmware timeout and the command window is surrounded by five zero-velocity
requests, including cleanup after interruption or RPC failure.

``--feet-loaded`` and ``--harness`` are operator attestations, not sensor
checks.  This is a command-path smoke test, not autonomous navigation or
obstacle avoidance.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import signal
import time
from typing import Any, Callable

import g1_bounded_walk_smoke as walk_safety


REQUIRED_FSM_ID = 501
REQUIRED_FSM_MODE = 0

MAX_YAW_RATE_RAD_S = 0.18
MAX_TURN_SECONDS = 1.00
COMMAND_HZ = 20.0
COMMAND_PERIOD_SECONDS = 1.0 / COMMAND_HZ
WATCHDOG_SECONDS = 0.25
STOP_REPETITIONS = 5
RPC_TIMEOUT_SECONDS = 1.0

DEFAULT_YAW_RATE_RAD_S = 0.12
DEFAULT_TURN_SECONDS = 0.50
DEFAULT_SDK_ROOT = Path.home() / "unitree_sdk2_python"
CONFIRMATION = "G1 BOUNDED LEFT TURN"

# Reuse the bounded-walk tool's side-effect-free validation and lazy SDK
# loader.  Importing that module does not import unitree_sdk2py or create a DDS
# participant; load_sdk() is called only after all execution gates pass.
validate_interface = walk_safety.validate_interface
resolve_sdk_root = walk_safety.resolve_sdk_root
load_sdk = walk_safety.load_sdk


def validate_turn(yaw_rate_rad_s: float, duration_s: float) -> tuple[float, float]:
    """Validate the initial-test direction and hard motion caps."""

    yaw_rate = float(yaw_rate_rad_s)
    duration = float(duration_s)
    if not math.isfinite(yaw_rate) or not 0.0 < yaw_rate <= MAX_YAW_RATE_RAD_S:
        raise ValueError(
            f"--omega must be finite, left/CCW (positive), and in "
            f"(0, {MAX_YAW_RATE_RAD_S:.2f}] rad/s"
        )
    if not math.isfinite(duration) or not 0.0 < duration <= MAX_TURN_SECONDS:
        raise ValueError(
            f"--duration must be finite and in (0, {MAX_TURN_SECONDS:.2f}] seconds"
        )
    return yaw_rate, duration


def require_stationary_fsm(client: Any) -> tuple[int, int]:
    """Apply the shared read-only check and pin this tool to exact FSM 501/0."""

    fsm_id, fsm_mode = walk_safety.require_stationary_fsm(client)
    if (fsm_id, fsm_mode) != (REQUIRED_FSM_ID, REQUIRED_FSM_MODE):
        raise RuntimeError(
            "motion refused: required exact FSM 501 and static fsm_mode 0, "
            f"observed FSM {fsm_id} and fsm_mode {fsm_mode}"
        )
    return fsm_id, fsm_mode


def send_zero_burst(
    client: Any,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Send exactly five checked zero-velocity requests."""

    walk_safety.send_zero_burst(
        client,
        repetitions=STOP_REPETITIONS,
        sleep=sleep,
    )


def execute_bounded_left_turn(
    client: Any,
    yaw_rate_rad_s: float,
    duration_s: float,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Send yaw-only left/CCW commands at 20 Hz with redundant cleanup."""

    yaw_rate, duration = validate_turn(yaw_rate_rad_s, duration_s)
    require_stationary_fsm(client)

    command_count = 0
    try:
        send_zero_burst(client, sleep=sleep)
        # Recheck after the pre-stop burst so a concurrent mode change cannot
        # be hidden by the initial read.
        require_stationary_fsm(client)

        command_limit = math.ceil(duration * COMMAND_HZ)
        started = monotonic()
        deadline = started + duration
        next_send = started
        while command_count < command_limit and monotonic() < deadline:
            walk_safety._rpc_code(
                client.SetVelocity(0.0, 0.0, yaw_rate, WATCHDOG_SECONDS),
                f"left-turn velocity request {command_count + 1}",
            )
            command_count += 1
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)
    finally:
        # SIGINT raises KeyboardInterrupt and SIGTERM is converted to it in
        # main().  Both therefore pass through this cleanup.  A lost process
        # or link is independently bounded by the 250 ms firmware watchdog.
        send_zero_burst(client, sleep=sleep)
    return command_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--omega", type=float, default=DEFAULT_YAW_RATE_RAD_S)
    parser.add_argument("--duration", type=float, default=DEFAULT_TURN_SECONDS)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--feet-loaded",
        action="store_true",
        help="attest that both feet are physically load-bearing",
    )
    parser.add_argument(
        "--harness",
        action="store_true",
        help="attest that the harness is fall protection, not suspending the feet",
    )
    parser.add_argument("--confirmation", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        yaw_rate, duration = validate_turn(args.omega, args.duration)
    except ValueError as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 bounded left-turn command plan")
    print(f"  interface: {args.interface}")
    print(f"  required state: FSM {REQUIRED_FSM_ID}, fsm_mode {REQUIRED_FSM_MODE}")
    print(f"  velocity: (+0.000, +0.000, +{yaw_rate:.3f}) m/s,m/s,rad/s")
    print(f"  command window: {duration:.3f} s at {COMMAND_HZ:.0f} Hz")
    print(f"  maximum nominal yaw: {yaw_rate * duration:.3f} rad")
    print(f"  per-command firmware watchdog: {WATCHDOG_SECONDS:.2f} s")
    print("  cleanup: five zero-velocity requests before and on every exit")
    print("  direction: left/counter-clockwise only")
    print("  mode transition: none")

    if not args.execute:
        print("[DRY RUN] No SDK import, DDS participant, RPC, or robot command occurred.")
        return 0
    if not args.feet_loaded:
        print("[REFUSED] --feet-loaded is required")
        return 2
    if not args.harness:
        print("[REFUSED] --harness is required")
        return 2
    if args.confirmation != CONFIRMATION:
        print(f"[REFUSED] provide --confirmation '{CONFIRMATION}'")
        return 2

    def _interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        validate_interface(args.interface)
        sdk_root = resolve_sdk_root(args.sdk_root)
        sdk = load_sdk(sdk_root)
        print(f"Verified SDK import: {sdk['origin']}")
        sdk["ChannelFactoryInitialize"](0, args.interface)
        client = sdk["LocoClient"]()
        client.SetTimeout(RPC_TIMEOUT_SECONDS)
        client.Init()
        fsm_id, fsm_mode = require_stationary_fsm(client)
        print(f"Verified start state: FSM {fsm_id}, fsm_mode {fsm_mode}")
        count = execute_bounded_left_turn(client, yaw_rate, duration)
        print(f"[COMPLETE] sent {count} bounded left-turn requests and final zero burst")
        return 0
    except KeyboardInterrupt:
        print("[INTERRUPTED] final zero burst was attempted; watchdog is 0.25 s")
        return 130
    except Exception as error:
        print(f"[ABORTED] {error}")
        return 3
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
