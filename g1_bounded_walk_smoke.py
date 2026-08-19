#!/usr/bin/env python3
"""Dry-run-first, bounded forward-walk smoke test for the Unitree G1.

The tool deliberately has no mode-transition path.  Execution is permitted
only when the robot already reports the locally verified regular locomotion
controller (FSM 501) in its static submode (fsm_mode 0).  Every non-zero
velocity request carries a 250 ms firmware timeout and is followed, including
on interruption or RPC failure, by a burst of zero-velocity requests.

This is a command-path smoke test, not autonomous navigation or obstacle
avoidance.  ``--feet-loaded`` and ``--harness`` are operator attestations; the
motion service does not provide a substitute for checking those conditions in
the physical workspace.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import time
from typing import Any, Callable


REQUIRED_FSM_ID = 501
REQUIRED_FSM_MODE = 0
GET_FSM_MODE_API_ID = 7002

MAX_FORWARD_MPS = 0.05
MAX_MOTION_SECONDS = 0.50
MAPPING_MAX_FORWARD_MPS = 0.10
MAPPING_MAX_MOTION_SECONDS = 1.00
WALKING_MAX_FORWARD_MPS = 0.20
WALKING_MAX_MOTION_SECONDS = 1.00
COMMAND_HZ = 20.0
COMMAND_PERIOD_SECONDS = 1.0 / COMMAND_HZ
WATCHDOG_SECONDS = 0.25
STOP_REPETITIONS = 5
STOP_INTERVAL_SECONDS = 0.03
RPC_TIMEOUT_SECONDS = 1.0

DEFAULT_FORWARD_MPS = 0.05
DEFAULT_MOTION_SECONDS = 0.40
DEFAULT_SDK_ROOT = Path.home() / "unitree_sdk2_python"
CONFIRMATION = "G1 BOUNDED FORWARD WALK"
MAPPING_CONFIRMATION = "G1 BOUNDED MAPPING STEP"
WALKING_CONFIRMATION = "G1 BOUNDED WALKING STEP"


def validate_motion(
    forward_mps: float,
    duration_s: float,
    *,
    max_forward_mps: float = MAX_FORWARD_MPS,
    max_duration_s: float = MAX_MOTION_SECONDS,
) -> tuple[float, float]:
    """Validate and normalize the only two motion parameters."""

    forward = float(forward_mps)
    duration = float(duration_s)
    if not math.isfinite(forward) or not 0.0 < forward <= max_forward_mps:
        raise ValueError(
            f"--forward must be finite and in (0, {max_forward_mps:.2f}] m/s"
        )
    if not math.isfinite(duration) or not 0.0 < duration <= max_duration_s:
        raise ValueError(
            f"--duration must be finite and in (0, {max_duration_s:.2f}] seconds"
        )
    return forward, duration


def validate_interface(name: str) -> str:
    if not name or name not in {entry[1] for entry in socket.if_nameindex()}:
        raise ValueError(f"network interface does not exist: {name!r}")
    if name == "lo":
        raise ValueError("the loopback interface cannot be used for the robot")
    return name


def resolve_sdk_root(value: str | os.PathLike[str]) -> Path:
    root = Path(value).expanduser().resolve()
    if not (root / "unitree_sdk2py" / "__init__.py").is_file():
        raise ValueError(f"not a unitree_sdk2_python source root: {root}")
    return root


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath((str(path.resolve()), str(root.resolve()))) == str(
            root.resolve()
        )
    except ValueError:
        return False


def load_sdk(sdk_root: Path) -> dict[str, Any]:
    """Import only the two SDK symbols needed by the executing path."""

    root_text = str(sdk_root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)

    loaded = sys.modules.get("unitree_sdk2py")
    if loaded is not None:
        origin = Path(getattr(loaded, "__file__", "")).resolve()
        if not _path_is_within(origin, sdk_root):
            raise RuntimeError(
                f"unitree_sdk2py was already loaded from {origin}, expected beneath {sdk_root}"
            )

    package = importlib.import_module("unitree_sdk2py")
    origin = Path(package.__file__).resolve()
    if not _path_is_within(origin, sdk_root):
        raise RuntimeError(f"unitree_sdk2py loaded from unexpected path: {origin}")

    channel = importlib.import_module("unitree_sdk2py.core.channel")
    loco = importlib.import_module("unitree_sdk2py.g1.loco.g1_loco_client")
    return {
        "origin": origin,
        "ChannelFactoryInitialize": channel.ChannelFactoryInitialize,
        "LocoClient": loco.LocoClient,
    }


def _rpc_code(value: Any, operation: str) -> int:
    """Require an explicit integer RPC return code."""

    if value is None or isinstance(value, bool):
        raise RuntimeError(f"{operation} returned no explicit RPC status")
    try:
        code = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{operation} returned invalid RPC status {value!r}") from error
    if code != 0:
        raise RuntimeError(f"{operation} failed with RPC code {code}")
    return code


def _integer_reply(reply: Any, operation: str) -> int:
    try:
        code, value = reply
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{operation} returned malformed reply {reply!r}") from error
    _rpc_code(code, operation)
    if value is None or isinstance(value, bool):
        raise RuntimeError(f"{operation} returned invalid value {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{operation} returned invalid value {value!r}") from error


def get_fsm_mode(client: Any) -> tuple[int, Any]:
    """Read fsm_mode across local SDK versions without issuing a mode command."""

    method = getattr(client, "GetFsmMode", None)
    if callable(method):
        return method()

    call = getattr(client, "_Call", None)
    if not callable(call):
        raise RuntimeError("the selected SDK cannot read fsm_mode")
    code, payload = call(GET_FSM_MODE_API_ID, "{}")
    if int(code) != 0:
        return code, None
    try:
        document = json.loads(payload)
    except (TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"GetFsmMode returned malformed payload {payload!r}") from error
    return code, document.get("data")


def require_stationary_fsm(client: Any) -> tuple[int, int]:
    """Require the exact already-active controller; never transition it."""

    fsm_id = _integer_reply(client.GetFsmId(), "GetFsmId")
    fsm_mode = _integer_reply(get_fsm_mode(client), "GetFsmMode")
    if fsm_id != REQUIRED_FSM_ID:
        raise RuntimeError(
            f"motion refused: required FSM {REQUIRED_FSM_ID}, observed {fsm_id}; "
            "this tool never changes FSM"
        )
    if fsm_mode != REQUIRED_FSM_MODE:
        raise RuntimeError(
            f"motion refused: required static fsm_mode {REQUIRED_FSM_MODE}, "
            f"observed {fsm_mode}"
        )
    return fsm_id, fsm_mode


def send_zero_burst(
    client: Any,
    *,
    repetitions: int = STOP_REPETITIONS,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Try every zero request, then fail if any explicit status was non-zero."""

    if repetitions < 1:
        raise ValueError("zero burst must contain at least one request")
    failures: list[str] = []
    for index in range(repetitions):
        try:
            _rpc_code(
                client.SetVelocity(0.0, 0.0, 0.0, WATCHDOG_SECONDS),
                f"zero velocity {index + 1}/{repetitions}",
            )
        except Exception as error:  # keep trying the remaining redundant stops
            failures.append(str(error))
        if index + 1 < repetitions:
            sleep(STOP_INTERVAL_SECONDS)
    if failures:
        raise RuntimeError("one or more zero-velocity RPCs failed: " + "; ".join(failures))


def execute_bounded_forward(
    client: Any,
    forward_mps: float,
    duration_s: float,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    max_forward_mps: float = MAX_FORWARD_MPS,
    max_duration_s: float = MAX_MOTION_SECONDS,
) -> int:
    """Send a straight command at 20 Hz, with redundant stop on every exit."""

    forward, duration = validate_motion(
        forward_mps,
        duration_s,
        max_forward_mps=max_forward_mps,
        max_duration_s=max_duration_s,
    )
    require_stationary_fsm(client)
    send_zero_burst(client, sleep=sleep)
    # Recheck after the pre-stop burst so a concurrent mode change cannot be
    # hidden by the initial check.
    require_stationary_fsm(client)

    command_count = 0
    command_limit = math.ceil(duration * COMMAND_HZ)
    started = monotonic()
    deadline = started + duration
    next_send = started
    try:
        while command_count < command_limit and monotonic() < deadline:
            _rpc_code(
                client.SetVelocity(forward, 0.0, 0.0, WATCHDOG_SECONDS),
                f"forward velocity request {command_count + 1}",
            )
            command_count += 1
            next_send += COMMAND_PERIOD_SECONDS
            delay = min(next_send, deadline) - monotonic()
            if delay > 0.0:
                sleep(delay)
    finally:
        # SIGINT raises KeyboardInterrupt and SIGTERM is converted to it by
        # main(), so both pass through this cleanup.  If the process or link is
        # lost outright, the last non-zero command independently expires after
        # WATCHDOG_SECONDS.
        send_zero_burst(client, sleep=sleep)
    return command_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--forward", type=float, default=DEFAULT_FORWARD_MPS)
    parser.add_argument("--duration", type=float, default=DEFAULT_MOTION_SECONDS)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--mapping-step",
        action="store_true",
        help="enable the separately confirmed stage-two cap of 0.10 m/s for 1.0 s",
    )
    parser.add_argument(
        "--walking-step",
        action="store_true",
        help="enable the separately confirmed known-working cap of 0.20 m/s for 1.0 s",
    )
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
    if args.mapping_step and args.walking_step:
        print("[INVALID] choose only one of --mapping-step or --walking-step")
        return 2
    if args.walking_step:
        profile = "walking-step"
        max_forward = WALKING_MAX_FORWARD_MPS
        max_duration = WALKING_MAX_MOTION_SECONDS
        confirmation = WALKING_CONFIRMATION
    elif args.mapping_step:
        profile = "mapping-step"
        max_forward = MAPPING_MAX_FORWARD_MPS
        max_duration = MAPPING_MAX_MOTION_SECONDS
        confirmation = MAPPING_CONFIRMATION
    else:
        profile = "initial-smoke"
        max_forward = MAX_FORWARD_MPS
        max_duration = MAX_MOTION_SECONDS
        confirmation = CONFIRMATION
    try:
        forward, duration = validate_motion(
            args.forward,
            args.duration,
            max_forward_mps=max_forward,
            max_duration_s=max_duration,
        )
    except ValueError as error:
        print(f"[INVALID] {error}")
        return 2

    print("G1 bounded straight-walk command plan")
    print(f"  profile: {profile}")
    print(f"  interface: {args.interface}")
    print(f"  required state: FSM {REQUIRED_FSM_ID}, fsm_mode {REQUIRED_FSM_MODE}")
    print(f"  velocity: (+{forward:.3f}, +0.000, +0.000) m/s,rad/s")
    print(f"  command window: {duration:.3f} s at {COMMAND_HZ:.0f} Hz")
    print(f"  per-command firmware watchdog: {WATCHDOG_SECONDS:.2f} s")
    print("  cleanup: repeated zero velocity; balance controller remains active")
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
    if args.confirmation != confirmation:
        print(f"[REFUSED] provide --confirmation '{confirmation}'")
        return 2

    client: Any = None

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
        count = execute_bounded_forward(
            client,
            forward,
            duration,
            max_forward_mps=max_forward,
            max_duration_s=max_duration,
        )
        print(f"[COMPLETE] sent {count} bounded forward requests and final zero burst")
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
