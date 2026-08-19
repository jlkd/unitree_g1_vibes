#!/usr/bin/env python3
"""Guarded G1 FSM 0 -> 1 -> 4 transition for a suspended robot.

This deliberately narrow tool does not command joints, velocity, arms, or the
waist. It uses the same staged FSM sequence as the locally verified hanger
bring-up: Damping first, then Ready. Each request is sent once and verified
before the next one.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Callable

from g1_left_arm_lift_test import (
    get_fsm_mode,
    load_official_sdk,
    resolve_sdk_root,
    validate_interface,
)


SOURCE_FSM = 0
DAMP_FSM = 1
TARGET_FSM = 4
CONFIRMATION = "G1 IS SUSPENDED CHANGE FSM 0 VIA 1 TO 4"
DEFAULT_SDK_ROOT = Path.home() / "unitree_sdk2_python"


def execute_transition_step(
    client: Any,
    *,
    source_fsm: int,
    target_fsm: int,
    timeout_s: float,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int | None]:
    """Send exactly one FSM request after proving the expected source."""

    code, current = client.GetFsmId()
    if int(code) != 0 or current is None:
        raise RuntimeError(f"GetFsmId failed: code={code}, value={current}")
    if int(current) != int(source_fsm):
        raise RuntimeError(
            f"transition refused: expected FSM {source_fsm}, found {int(current)}"
        )

    mode_code, mode = get_fsm_mode(client)
    if int(mode_code) != 0:
        raise RuntimeError(f"GetFsmMode failed: code={mode_code}, value={mode}")

    result = client.SetFsmId(int(target_fsm))
    if int(result) != 0:
        raise RuntimeError(f"SetFsmId({target_fsm}) failed with code {result}")

    deadline = monotonic() + timeout_s
    last_code: int | None = None
    last_fsm: int | None = None
    while monotonic() < deadline:
        last_code, value = client.GetFsmId()
        last_code = int(last_code)
        last_fsm = None if value is None else int(value)
        if last_code == 0 and last_fsm == int(target_fsm):
            final_mode_code, final_mode = get_fsm_mode(client)
            if int(final_mode_code) != 0:
                raise RuntimeError(
                    f"FSM reached {target_fsm}, but GetFsmMode failed: "
                    f"code={final_mode_code}"
                )
            return last_fsm, final_mode
        sleep(0.1)

    raise RuntimeError(
        f"FSM {source_fsm}->{target_fsm} did not complete within {timeout_s:.1f}s; "
        f"last code={last_code}, last FSM={last_fsm}"
    )


def execute_ready_sequence(
    client: Any,
    *,
    timeout_s: float,
    settle_s: float = 1.0,
) -> tuple[int, int | None]:
    """Move from Zero Torque through verified Damping into Ready."""

    execute_transition_step(
        client,
        source_fsm=SOURCE_FSM,
        target_fsm=DAMP_FSM,
        timeout_s=timeout_s,
    )
    time.sleep(settle_s)
    return execute_transition_step(
        client,
        source_fsm=DAMP_FSM,
        target_fsm=TARGET_FSM,
        timeout_s=timeout_s,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="eno2")
    parser.add_argument("--sdk-root", default=str(DEFAULT_SDK_ROOT))
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--suspended", action="store_true")
    parser.add_argument("--confirmation", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.timeout) or not 5.0 <= args.timeout <= 20.0:
        print("[INVALID] --timeout must be finite and within [5, 20] seconds")
        return 2

    print(
        "Planned G1 mode transition: FSM 0 (Zero Torque) -> "
        "FSM 1 (Damping) -> FSM 4 (Ready/locked stand)"
    )
    print("Joint/velocity command: none")
    print("SetFsmId requests: one target 1, then one target 4; each must verify")
    if not args.execute:
        print("[DRY RUN] No SDK import, DDS initialization, RPC call, or robot command occurred.")
        return 0
    if not args.suspended:
        print("[REFUSED] --suspended is required for this narrow transition tool")
        return 2
    if args.confirmation != CONFIRMATION:
        print(f"[REFUSED] provide --confirmation '{CONFIRMATION}'")
        return 2

    try:
        validate_interface(args.interface)
        sdk_root = resolve_sdk_root(args.sdk_root)
        sdk = load_official_sdk(sdk_root)
        print(f"Verified SDK import: {sdk['origin']}")
        sdk["ChannelFactoryInitialize"](0, args.interface)
        client = sdk["LocoClient"]()
        client.SetTimeout(3.0)
        client.Init()
        fsm, mode = execute_ready_sequence(client, timeout_s=args.timeout)
        print(f"[VERIFIED] reported FSM {fsm}, fsm_mode {mode}")
        print("Allow the ready trajectory to settle before any upper-body ownership test.")
        return 0
    except Exception as error:
        print(f"[ABORTED] {error}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
