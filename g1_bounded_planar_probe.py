#!/usr/bin/env python3
"""Dry-run-first, strictly bounded planar-velocity probe for the Unitree G1.

The probe accepts signed body-frame forward (``vx``), lateral (``vy``), and
yaw-rate (``omega``) components, including diagonal motion.  It deliberately
has no mode-transition path: execution is allowed only when the robot already
reports the locally verified regular locomotion controller, exact FSM 501 and
exact ``fsm_mode`` 0.

Every non-zero request is refreshed at 20 Hz and carries a 250 ms firmware
watchdog.  The command window is surrounded by five checked zero-velocity
requests, and cleanup is also attempted after interruption or RPC failure.
``--feet-loaded`` and ``--harness`` are operator attestations, not sensor
checks.  This is a command-path probe, not navigation or obstacle avoidance.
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

# Conservative first-planar-test limits.  The translational norm cap prevents
# a diagonal request from exceeding the maximum straight-line speed merely by
# combining two individually valid components.
MAX_ABS_VX_MPS = 0.10
MAX_ABS_VY_MPS = 0.15
MAX_TRANSLATIONAL_MPS = 0.15
MAX_ABS_OMEGA_RAD_S = 0.30
MAX_MOTION_SECONDS = 2.00

COMMAND_HZ = 20.0
COMMAND_PERIOD_SECONDS = 1.0 / COMMAND_HZ
WATCHDOG_SECONDS = 0.25
STOP_REPETITIONS = 5
RPC_TIMEOUT_SECONDS = 1.0

DEFAULT_VX_MPS = 0.0
DEFAULT_VY_MPS = 0.0
DEFAULT_OMEGA_RAD_S = 0.0
DEFAULT_MOTION_SECONDS = 0.60
DEFAULT_SDK_ROOT = Path.home() / "unitree_sdk2_python"
CONFIRMATION = "G1 BOUNDED PLANAR VELOCITY"

# Reuse the bounded-walk tool's side-effect-free interface validation and lazy
# SDK loader.  Importing g1_bounded_walk_smoke does not initialize DDS.
validate_interface = walk_safety.validate_interface
resolve_sdk_root = walk_safety.resolve_sdk_root
load_sdk = walk_safety.load_sdk


def validate_motion(
    vx_mps: float,
    vy_mps: float,
    omega_rad_s: float,
    duration_s: float,
) -> tuple[float, float, float, float]:
    """Validate finite signed axes, conservative caps, and command duration."""

    vx = float(vx_mps)
    vy = float(vy_mps)
    omega = float(omega_rad_s)
    duration = float(duration_s)

    values = (("--vx", vx), ("--vy", vy), ("--omega", omega), ("--duration", duration))
    for name, value in values:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if abs(vx) > MAX_ABS_VX_MPS:
        raise ValueError(f"--vx must be in [-{MAX_ABS_VX_MPS:.2f}, {MAX_ABS_VX_MPS:.2f}] m/s")
    if abs(vy) > MAX_ABS_VY_MPS:
        raise ValueError(f"--vy must be in [-{MAX_ABS_VY_MPS:.2f}, {MAX_ABS_VY_MPS:.2f}] m/s")
    if math.hypot(vx, vy) > MAX_TRANSLATIONAL_MPS:
        raise ValueError(
            f"the sqrt(vx^2 + vy^2) translational speed must not exceed "
            f"{MAX_TRANSLATIONAL_MPS:.2f} m/s"
        )
    if abs(omega) > MAX_ABS_OMEGA_RAD_S:
        raise ValueError(
            f"--omega must be in [-{MAX_ABS_OMEGA_RAD_S:.2f}, "
            f"{MAX_ABS_OMEGA_RAD_S:.2f}] rad/s"
        )
    if vx == 0.0 and vy == 0.0 and omega == 0.0:
        raise ValueError("at least one of --vx, --vy, or --omega must be non-zero")
    if not 0.0 < duration <= MAX_MOTION_SECONDS:
        raise ValueError(
            f"--duration must be in (0, {MAX_MOTION_SECONDS:.2f}] seconds"
        )
    return vx, vy, omega, duration


def require_stationary_fsm(client: Any) -> tuple[int, int]:
    """Apply the shared read-only check and independently pin exact 501/0."""

    fsm_id, fsm_mode = walk_safety.require_stationary_fsm(client)
    if (fsm_id, fsm_mode) != (REQUIRED_FSM_ID, REQUIRED_FSM_MODE):
        raise RuntimeError(
            "motion refused: required exact FSM 501 and fsm_mode 0, "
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


def execute_bounded_planar(
    client: Any,
    vx_mps: float,
    vy_mps: float,
    omega_rad_s: float,
    duration_s: float,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Send a bounded planar command at 20 Hz with redundant cleanup."""

    vx, vy, omega, duration = validate_motion(
        vx_mps,
        vy_mps,
        omega_rad_s,
        duration_s,
    )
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
                client.SetVelocity(vx, vy, omega, WATCHDOG_SECONDS),
                f"planar velocity request {command_count + 1}",
            )
            command_count += 1
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)
    finally:
        # SIGINT raises KeyboardInterrupt and SIGTERM is converted to it by
        # main().  Link/process loss remains bounded by the firmware watchdog.
        send_zero_burst(client, sleep=sleep)
    return command_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--vx", type=float, default=DEFAULT_VX_MPS)
    parser.add_argument("--vy", type=float, default=DEFAULT_VY_MPS)
    parser.add_argument("--omega", type=float, default=DEFAULT_OMEGA_RAD_S)
    parser.add_argument("--duration", type=float, default=DEFAULT_MOTION_SECONDS)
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
        vx, vy, omega, duration = validate_motion(
            args.vx,
            args.vy,
            args.omega,
            args.duration,
        )
    except ValueError as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 bounded planar-velocity command plan")
    print(f"  interface: {args.interface}")
    print(f"  required state: exact FSM {REQUIRED_FSM_ID}, fsm_mode {REQUIRED_FSM_MODE}")
    print(f"  body velocity (vx, vy, omega): ({vx:+.3f}, {vy:+.3f}, {omega:+.3f})")
    print(f"  command window: {duration:.3f} s at {COMMAND_HZ:.0f} Hz")
    print(f"  per-command firmware watchdog: {WATCHDOG_SECONDS:.2f} s")
    print("  cleanup: five zero-velocity requests before and on every exit")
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
        count = execute_bounded_planar(client, vx, vy, omega, duration)
        print(f"[COMPLETE] sent {count} bounded planar requests and final zero burst")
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
