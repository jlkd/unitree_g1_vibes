#!/usr/bin/env python3
"""Guarded G1 Damping -> Ready -> regular-motion-501 transition.

This deliberately narrow utility sends no walking, joint, arm, waist, height,
balance-mode, or gait command.  The only state-changing RPCs are exactly one
``SetFsmId(4)`` request followed by exactly one ``SetFsmId(501)`` request.
Every state is read back with ``fsm_mode == 0`` before the sequence continues.

Without ``--execute`` the program is a dry run and imports no Unitree SDK.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Callable


SOURCE_FSM = 1
READY_FSM = 4
TARGET_FSM = 501
STATIC_FSM_MODE = 0
CONFIRMATION = "ENTER G1 FSM 501 WITH FEET LOADED"
DEFAULT_INTERFACE = "eno2"
DEFAULT_SDK_ROOT = Path.home() / "unitree_sdk2_python"
POLL_SECONDS = 0.1
ZERO_DURATION_SECONDS = 0.25
ZERO_REPEATS = 3
GET_FSM_MODE_API_ID = 7002


def validate_interface(name: str) -> str:
    """Require an existing, explicitly named network interface."""

    if not name or name not in {entry[1] for entry in socket.if_nameindex()}:
        raise ValueError(f"network interface does not exist: {name!r}")
    return name


def resolve_sdk_root(value: str | os.PathLike[str]) -> Path:
    """Resolve the expected SDK source tree without importing it."""

    root = Path(value).expanduser().resolve()
    if not (root / "unitree_sdk2py" / "__init__.py").is_file():
        raise ValueError(f"not a unitree_sdk2_python source root: {root}")
    return root


def _is_within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath((str(path.resolve()), str(root.resolve()))) == str(
            root.resolve()
        )
    except ValueError:
        return False


def load_sdk(sdk_root: Path) -> dict[str, Any]:
    """Import only the two SDK symbols needed by an authorized execution."""

    root_text = str(sdk_root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)

    package = importlib.import_module("unitree_sdk2py")
    origin = Path(package.__file__).resolve()
    if not _is_within(origin, sdk_root):
        raise RuntimeError(
            f"unitree_sdk2py loaded from {origin}, expected beneath {sdk_root}"
        )

    channel = importlib.import_module("unitree_sdk2py.core.channel")
    loco = importlib.import_module("unitree_sdk2py.g1.loco.g1_loco_client")
    return {
        "origin": origin,
        "ChannelFactoryInitialize": channel.ChannelFactoryInitialize,
        "LocoClient": loco.LocoClient,
    }


def get_fsm_mode(client: Any) -> tuple[Any, Any]:
    """Read fsm_mode across the two locally installed G1 SDK variants."""

    getter = getattr(client, "GetFsmMode", None)
    if callable(getter):
        return getter()

    call = getattr(client, "_Call", None)
    if not callable(call):
        raise RuntimeError("the selected SDK cannot read fsm_mode")
    reply = call(GET_FSM_MODE_API_ID, "{}")
    if not isinstance(reply, tuple) or len(reply) != 2:
        raise RuntimeError(f"invalid GetFsmMode RPC response: {reply!r}")
    code, payload = reply
    if int(code) != 0:
        return code, None
    try:
        document = json.loads(payload)
    except (TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"GetFsmMode returned malformed payload {payload!r}"
        ) from error
    return code, document.get("data")


def read_exact_state(client: Any) -> tuple[int, int]:
    """Read and validate both high-level state values and RPC return codes."""

    id_reply = client.GetFsmId()
    if not isinstance(id_reply, tuple) or len(id_reply) != 2:
        raise RuntimeError(f"invalid GetFsmId response: {id_reply!r}")
    id_code, fsm_value = id_reply
    if int(id_code) != 0 or fsm_value is None:
        raise RuntimeError(f"GetFsmId failed: code={id_code}, value={fsm_value}")

    mode_reply = get_fsm_mode(client)
    if not isinstance(mode_reply, tuple) or len(mode_reply) != 2:
        raise RuntimeError(f"invalid GetFsmMode response: {mode_reply!r}")
    mode_code, mode_value = mode_reply
    if int(mode_code) != 0 or mode_value is None:
        raise RuntimeError(
            f"GetFsmMode failed: code={mode_code}, value={mode_value}"
        )

    return int(fsm_value), int(mode_value)


def require_state(client: Any, expected_fsm: int) -> tuple[int, int]:
    """Require one exact static state before issuing a transition request."""

    fsm, mode = read_exact_state(client)
    if fsm != int(expected_fsm) or mode != STATIC_FSM_MODE:
        raise RuntimeError(
            "transition refused: expected "
            f"FSM {expected_fsm}/fsm_mode {STATIC_FSM_MODE}, found FSM {fsm}/fsm_mode {mode}"
        )
    return fsm, mode


def wait_for_static_target(
    client: Any,
    *,
    source_fsm: int,
    target_fsm: int,
    timeout_s: float,
    settle_s: float,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Poll until the target remains exact and static for ``settle_s``."""

    deadline = monotonic() + timeout_s
    target_since: float | None = None
    last_fsm = source_fsm
    last_mode = STATIC_FSM_MODE

    while monotonic() < deadline:
        fsm, mode = read_exact_state(client)
        last_fsm, last_mode = fsm, mode
        if mode == 2:
            raise RuntimeError(
                f"feet-unloaded fsm_mode 2 while waiting for FSM {target_fsm}"
            )
        if mode not in (0, 1):
            raise RuntimeError(
                f"unexpected fsm_mode {mode} while waiting for FSM {target_fsm}"
            )

        if fsm == target_fsm and mode == STATIC_FSM_MODE:
            now = monotonic()
            if target_since is None:
                target_since = now
            if now - target_since >= settle_s:
                return fsm, mode
        elif fsm == target_fsm:
            # A legitimate posture/balance transition may report dynamic
            # mode 1 briefly.  It is never accepted as the final state.
            target_since = None
        elif fsm == source_fsm and target_since is None:
            # The accepted request may need a short interval to take effect.
            pass
        elif fsm == source_fsm:
            raise RuntimeError(
                f"FSM regressed from target {target_fsm} to source {source_fsm} during settle"
            )
        else:
            raise RuntimeError(
                f"unexpected FSM {fsm} while waiting for {source_fsm}->{target_fsm}"
            )
        sleep(POLL_SECONDS)

    raise RuntimeError(
        f"FSM {source_fsm}->{target_fsm} did not settle within {timeout_s:.1f}s; "
        f"last FSM={last_fsm}, fsm_mode={last_mode}"
    )


def transition_once(
    client: Any,
    *,
    source_fsm: int,
    target_fsm: int,
    timeout_s: float,
    settle_s: float,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Verify the source, send one request, then verify the settled target."""

    require_state(client, source_fsm)
    result = client.SetFsmId(int(target_fsm))
    if result is None or int(result) != 0:
        raise RuntimeError(f"SetFsmId({target_fsm}) failed with code {result}")
    return wait_for_static_target(
        client,
        source_fsm=source_fsm,
        target_fsm=target_fsm,
        timeout_s=timeout_s,
        settle_s=settle_s,
        monotonic=monotonic,
        sleep=sleep,
    )


def execute_sequence(
    client: Any,
    *,
    timeout_s: float,
    settle_s: float,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Perform only FSM 1/static -> 4/static -> 501/static."""

    transition_once(
        client,
        source_fsm=SOURCE_FSM,
        target_fsm=READY_FSM,
        timeout_s=timeout_s,
        settle_s=settle_s,
        monotonic=monotonic,
        sleep=sleep,
    )
    return transition_once(
        client,
        source_fsm=READY_FSM,
        target_fsm=TARGET_FSM,
        timeout_s=timeout_s,
        settle_s=settle_s,
        monotonic=monotonic,
        sleep=sleep,
    )


def execute_from_ready(
    client: Any,
    *,
    timeout_s: float,
    settle_s: float,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Resume only from an independently verified Ready/static state."""

    return transition_once(
        client,
        source_fsm=READY_FSM,
        target_fsm=TARGET_FSM,
        timeout_s=timeout_s,
        settle_s=settle_s,
        monotonic=monotonic,
        sleep=sleep,
    )


def send_repeated_zero_velocity(
    client: Any,
    *,
    repeats: int = ZERO_REPEATS,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Best-effort cleanup; inspect and report every zero-command result."""

    errors: list[str] = []
    for attempt in range(1, repeats + 1):
        try:
            result = client.SetVelocity(0.0, 0.0, 0.0, ZERO_DURATION_SECONDS)
            if result is None or int(result) != 0:
                errors.append(f"zero velocity attempt {attempt} returned {result}")
        except Exception as error:  # cleanup must continue through all repeats
            errors.append(f"zero velocity attempt {attempt} raised {error}")
        if attempt < repeats:
            sleep(0.03)
    return errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--interface", default=DEFAULT_INTERFACE)
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--resume-ready",
        action="store_true",
        help="require FSM 4/mode 0 and issue only the final SetFsmId(501)",
    )
    parser.add_argument(
        "--feet-loaded",
        action="store_true",
        help="confirm both feet are physically load-bearing",
    )
    parser.add_argument(
        "--harness",
        action="store_true",
        help="confirm the rated harness is attached for fall protection",
    )
    parser.add_argument("--confirmation", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.timeout) or not 5.0 <= args.timeout <= 30.0:
        print("[INVALID] --timeout must be finite and within [5, 30] seconds")
        return 2
    if not math.isfinite(args.settle) or not 0.2 <= args.settle <= 5.0:
        print("[INVALID] --settle must be finite and within [0.2, 5] seconds")
        return 2
    if args.settle >= args.timeout:
        print("[INVALID] --settle must be shorter than --timeout")
        return 2

    if args.resume_ready:
        print("Planned transition: verified FSM 4/mode 0 -> FSM 501/mode 0")
        print("State-changing calls: SetFsmId(501) once; FSM 4 is not repeated")
    else:
        print("Planned transition: FSM 1/mode 0 -> FSM 4/mode 0 -> FSM 501/mode 0")
        print("State-changing calls: SetFsmId(4) once, then SetFsmId(501) once")
    print("Walking/joint/arm/waist/height/gait commands: none")
    print("Final cleanup: three short zero-velocity watchdog commands")
    print(
        "Physical requirement: both feet load-bearing; rated harness attached only "
        "for fall protection; clear area; operator holding the remote/e-stop."
    )
    print(
        "A mode transition can change posture or cause a balance step even though "
        "this program never commands translation."
    )

    if not args.execute:
        print("[DRY RUN] No SDK import, DDS initialization, RPC, or robot command occurred.")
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

    client: Any = None
    client_initialized = False
    exit_code = 0
    try:
        validate_interface(args.interface)
        sdk_root = resolve_sdk_root(args.sdk_root)
        sdk = load_sdk(sdk_root)
        print(f"Verified SDK import: {sdk['origin']}")
        sdk["ChannelFactoryInitialize"](0, args.interface)
        client = sdk["LocoClient"]()
        client.SetTimeout(3.0)
        client.Init()
        client_initialized = True

        expected_initial = READY_FSM if args.resume_ready else SOURCE_FSM
        initial = require_state(client, expected_initial)
        print(f"Verified initial state: FSM {initial[0]}, fsm_mode {initial[1]}")
        executor = execute_from_ready if args.resume_ready else execute_sequence
        final = executor(client, timeout_s=args.timeout, settle_s=args.settle)
        print(f"[VERIFIED] reported FSM {final[0]}, fsm_mode {final[1]}")
        print("No locomotion command was sent. Keep the operator stop ready.")
    except Exception as error:
        print(f"[ABORTED] {error}")
        exit_code = 3
    finally:
        if client_initialized:
            cleanup_errors = send_repeated_zero_velocity(client)
            if cleanup_errors:
                for error in cleanup_errors:
                    print(f"[CLEANUP WARNING] {error}")
                exit_code = 3
            else:
                print("[CLEANUP] three zero-velocity watchdog commands accepted")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
