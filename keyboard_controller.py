#!/usr/bin/env python3
"""
keyboard_controller.py – simple WASD-style tele-op for Unitree G-1.

The script:
1. Runs the hanger boot sequence so the robot starts balancing.
2. Enters a curses UI where you can drive with the keys below.

Controls
---------
    W / S : forward / backward velocity
    A / D : yaw left / right (turn)
    Q / E : lateral left / right (optional, G-1 supports side-step)
    Space : stop (zero velocities)
    Z/Esc  : stop and exit while keeping the balance controller active

Commands use a short firmware timeout and are refreshed while a key is held.
If this process or the network dies, the last command expires after 0.25 s.
"""

from __future__ import annotations

import argparse
import threading

# ------------------------------------------------------------------------
# Notes on the 2025-04-28 update
# ------------------------------------------------------------------------
#
# * Continuous command _while a key is physically held_. As soon as the key is
#   released the corresponding velocity is reset to **zero**.
# * Supports holding several keys together – e.g. **W + A** to move forward
#   while turning left.
#
# This requires real “key-up” events which the `curses` module cannot provide.
# We now use the lightweight third-party `pynput` package to poll the current
# key state.  It communicates with the X-server (Linux), Win32, or Quartz and
# therefore works for normal users on typical desktop sessions (no sudo).
# Curses is kept only for drawing the tiny on-screen HUD.
#
# When running under Wayland `pynput` might still fall back to reading
# `/dev/input/event*`; in that corner-case you’d again need the permissions or
# group/udev tweaks previously mentioned.
# ------------------------------------------------------------------------

import time

# Third-party ---------------------------------------------------------------

import curses

# We now use the cross-platform `pynput` library which reads key events via the
# X server / Win32 API / Quartz, so it works unprivileged on desktop Linux,
# macOS and Windows.  On Wayland sessions `pynput` falls back to /dev/input and
# may again need the permissions discussed earlier—but on X11 (the default on
# many distros) it works out-of-the-box.

try:
    from pynput.keyboard import Listener, Key, KeyCode  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "The 'pynput' package is required for keyboard_controller.py.\n"
        "Install with:  pip install pynput"
    ) from exc

from hanger_boot_sequence import hanger_boot_sequence


# ---------------------------------------------------------------------------
# Parameter defaults
# ---------------------------------------------------------------------------

DEFAULT_LIN_SPEED = 0.20  # m/s
DEFAULT_LATERAL_SPEED = 0.08  # m/s
DEFAULT_ANG_SPEED = 0.18  # rad/s
DEFAULT_TURBO = 1.5

SEND_PERIOD = 0.05  # seconds (20 Hz)
COMMAND_DURATION = 0.25  # firmware watchdog, seconds
READY_FSM_ID = 501


def drive_loop(
    stdscr: "curses._CursesWindow",
    bot,
    linear_speed: float,
    lateral_speed: float,
    angular_speed: float,
    turbo_multiplier: float,
) -> None:
    # Curses setup for a tiny on–screen HUD.
    curses.cbreak()
    stdscr.nodelay(True)  # Make getch() non-blocking so the UI stays alive.

    # ------------------------------------------------------------------
    # Internal state
    # ------------------------------------------------------------------
    last_send = 0.0

    # ------------------------------------------------------------------
    # Keyboard listener setup (pynput)
    # ------------------------------------------------------------------

    pressed_keys: set[object] = set()  # holds Key / single-char strings
    pressed_lock = threading.Lock()

    def _on_press(key):  # noqa: D401 – tiny helper
        """Callback – store the key object / char in *pressed_keys*."""
        with pressed_lock:
            if isinstance(key, KeyCode) and key.char is not None:
                pressed_keys.add(key.char.lower())
            else:
                pressed_keys.add(key)

    def _on_release(key):
        with pressed_lock:
            if isinstance(key, KeyCode) and key.char is not None:
                pressed_keys.discard(key.char.lower())
            else:
                pressed_keys.discard(key)

    listener = Listener(on_press=_on_press, on_release=_on_release)
    listener.start()

    def key(name: str) -> bool:  # helper similar to keyboard.is_pressed
        with pressed_lock:
            if name == "space":
                return Key.space in pressed_keys
            if name == "esc":
                return Key.esc in pressed_keys
            if name == "shift":
                shift_keys = {
                    getattr(Key, "shift", None),
                    getattr(Key, "shift_l", None),
                    getattr(Key, "shift_r", None),
                }
                return any(item is not None and item in pressed_keys for item in shift_keys)
            return name in pressed_keys

    try:
        while True:
            # ------------------------------------------------------------------
            # 1.  Build/refresh the target velocity based on current key states.
            # ------------------------------------------------------------------

            speed_scale = turbo_multiplier if key("shift") else 1.0

            if key("w") and not key("s"):
                vx = linear_speed * speed_scale
            elif key("s") and not key("w"):
                vx = -linear_speed * speed_scale
            else:
                vx = 0.0

            if key("q") and not key("e"):
                vy = lateral_speed * speed_scale
            elif key("e") and not key("q"):
                vy = -lateral_speed * speed_scale
            else:
                vy = 0.0

            if key("a") and not key("d"):
                omega = angular_speed * speed_scale
            elif key("d") and not key("a"):
                omega = -angular_speed * speed_scale
            else:
                omega = 0.0

            # Space bar – an emergency stop of sorts that zeroes everything no
            # matter what other keys are held.
            if key("space"):
                vx = vy = omega = 0.0

            # ------------------------------------------------------------------
            # 2.  Handle exit conditions.
            # ------------------------------------------------------------------
            if key("z"):
                break

            if key("esc"):
                break

            # ------------------------------------------------------------------
            # 3.  Send the command at the configured rate and update HUD.
            # ------------------------------------------------------------------
            now = time.monotonic()
            if now - last_send >= SEND_PERIOD:
                code = bot.SetVelocity(vx, vy, omega, COMMAND_DURATION)
                if code != 0:
                    raise RuntimeError(f"velocity RPC failed with code {code}")
                last_send = now

                stdscr.erase()
                stdscr.addstr(0, 0, "Hold keys to drive – Shift: turbo  Space: stop  Z/Esc: stop+exit")
                stdscr.addstr(2, 0, f"vx: {vx:+.2f}  vy: {vy:+.2f}  omega: {omega:+.2f}")
                stdscr.refresh()

            # A very small sleep keeps CPU usage civilised (<1 % on typical PCs).
            time.sleep(0.005)

    finally:
        listener.stop()
        # Send repeated zero-velocity commands for resilience. The short
        # command duration above is the independent fallback if these fail.
        for _ in range(3):
            try:
                bot.SetVelocity(0.0, 0.0, 0.0, COMMAND_DURATION)
            except Exception:
                pass
            time.sleep(0.03)


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--iface", default="eno2", help="network interface connected to robot")
    parser.add_argument(
        "--linear",
        type=float,
        default=DEFAULT_LIN_SPEED,
        help="forward/reverse speed in m/s",
    )
    parser.add_argument(
        "--lateral",
        type=float,
        default=DEFAULT_LATERAL_SPEED,
        help="sideways speed in m/s",
    )
    parser.add_argument(
        "--angular",
        type=float,
        default=DEFAULT_ANG_SPEED,
        help="turn rate in rad/s",
    )
    parser.add_argument(
        "--turbo",
        type=float,
        default=DEFAULT_TURBO,
        help="speed multiplier while Shift is held",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="read and print FSM state without sending control commands",
    )
    parser.add_argument(
        "--no-boot",
        action="store_true",
        help="require the robot to already be in the walking FSM",
    )
    args = parser.parse_args()

    if min(args.linear, args.lateral, args.angular) <= 0 or args.turbo < 1.0:
        raise SystemExit("drive speeds must be positive and turbo must be at least 1.0")

    if args.check_only or args.no_boot:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

        ChannelFactoryInitialize(0, args.iface)
        bot = LocoClient()
        bot.SetTimeout(3.0)
        bot.Init()
        code, fsm_id = bot.GetFsmId()
        mode_code, fsm_mode = bot.GetFsmMode()
        if code != 0 or mode_code != 0:
            raise RuntimeError(
                f"Unable to read robot FSM (id code {code}, mode code {mode_code})"
            )
        print(f"Robot state: FSM {fsm_id}, mode {fsm_mode}")
        if args.check_only:
            return
        if fsm_id != READY_FSM_ID:
            raise RuntimeError(
                f"Robot is in FSM {fsm_id}; expected ready FSM {READY_FSM_ID}"
            )
    else:
        confirmation = input(
            "Robot must be secured in its hanger with a clear area. "
            "Type START to run the boot sequence: "
        )
        if confirmation != "START":
            raise SystemExit("Cancelled; no robot commands sent")
        bot = hanger_boot_sequence(iface=args.iface)

    code, fsm_id = bot.GetFsmId()
    if code != 0 or fsm_id != READY_FSM_ID:
        raise RuntimeError(
            f"Robot is not ready for keyboard control (code {code}, FSM {fsm_id})"
        )

    curses.wrapper(
        drive_loop,
        bot,
        args.linear,
        args.lateral,
        args.angular,
        args.turbo,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; motion watchdog will expire within 0.25 s.")
