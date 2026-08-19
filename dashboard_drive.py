#!/usr/bin/env python3
"""Minimal, explicitly enabled G1 dashboard locomotion adapter.

This module contains only sport-mode velocity control.  It never boots the
robot, changes torque state, drives arms/hands/waist, or imports those APIs.
The caller must require an already supported G1 in ready FSM 501.
"""

from __future__ import annotations

import time
from typing import Any


READY_FSM_ID = 501
COMMAND_DURATION = 0.25


class DashboardDrive:
    def __init__(self, iface: str) -> None:
        self.iface = iface
        self.bot: Any = None
        self.active = False
        self.last_command = (0.0, 0.0, 0.0)

    def initialize(self) -> tuple[int, int]:
        """Connect read/write control and require the existing walking FSM."""

        # Lazy imports are a safety boundary: importing the passive dashboard
        # cannot initialize DDS or create a robot client.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

        ChannelFactoryInitialize(0, self.iface)
        bot = LocoClient()
        bot.SetTimeout(3.0)
        bot.Init()

        code, fsm_id = bot.GetFsmId()
        mode_code, fsm_mode = bot.GetFsmMode()
        if code != 0 or mode_code != 0:
            raise RuntimeError(
                f"Unable to read robot FSM (id code {code}, mode code {mode_code})"
            )
        if int(fsm_id) != READY_FSM_ID:
            raise RuntimeError(
                f"Robot is in FSM {fsm_id}; dashboard drive requires ready FSM {READY_FSM_ID}"
            )
        if int(fsm_mode) == 2:
            raise RuntimeError("Robot reports unloaded feet (mode 2); drive remains disabled")

        self.bot = bot
        self.active = True
        self.stop(repeat=3)
        return int(fsm_id), int(fsm_mode)

    def send(self, vx: float, vy: float, omega: float) -> None:
        if not self.active or self.bot is None:
            raise RuntimeError("Dashboard drive is not active")
        code = self.bot.SetVelocity(float(vx), float(vy), float(omega), COMMAND_DURATION)
        if code != 0:
            self.active = False
            raise RuntimeError(f"Velocity RPC failed with code {code}; drive disabled")
        self.last_command = (float(vx), float(vy), float(omega))

    def stop(self, repeat: int = 1) -> None:
        if self.bot is None:
            return
        for _ in range(max(1, repeat)):
            try:
                self.bot.SetVelocity(0.0, 0.0, 0.0, COMMAND_DURATION)
            except Exception:
                pass
            if repeat > 1:
                time.sleep(0.03)
        self.last_command = (0.0, 0.0, 0.0)

    def close(self) -> None:
        self.stop(repeat=3)
        self.active = False


__all__ = ["DashboardDrive", "READY_FSM_ID", "COMMAND_DURATION"]
