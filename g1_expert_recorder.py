#!/usr/bin/env python3
"""Passive whole-body expert-demonstration recorder for the Unitree G1.

The live mode subscribes only to ``rt/lowstate``.  The application contains no
robot-command publisher and never enters or leaves Zero Torque, Damp, walking,
or balance modes.  Robot mode selection remains an external operator action.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any

import expert_recorder_core as core


DEFAULT_OUTPUT_ROOT = Path.home() / "g1_expert_data"
COLLECTION_REGIMES = (
    "whole_body_zero_torque_supported",
    "lower_balance_upper_free",
    "normal_mode_static_test",
)
SUPPORT_OPTIONS = ("harness", "rigid_support", "none")
PHASES = ("approach", "contact", "bilateral_hold", "lift_start", "lift_apex", "release")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only G1 whole-body expert demonstration recorder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iface", default="eno2", help="robot-facing Ethernet interface")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--task", default="reach_hold_lift")
    parser.add_argument("--pre-roll", type=float, default=2.0, help="seconds saved before Start")
    parser.add_argument("--post-roll", type=float, default=1.0, help="seconds saved after Stop")
    parser.add_argument("--sample-hz", type=float, default=50.0, help="dataset sampling rate")
    parser.add_argument("--warmup", type=float, default=2.0, help="healthy data required before Start")
    parser.add_argument("--max-age", type=float, default=0.25, help="maximum healthy LowState age")
    parser.add_argument(
        "--collection-regime", choices=COLLECTION_REGIMES, default=COLLECTION_REGIMES[0]
    )
    parser.add_argument("--mechanical-support", choices=SUPPORT_OPTIONS, default="harness")
    parser.add_argument("--cup-state", choices=tuple(core.CUP_MASSES_KG), default="empty")
    parser.add_argument("--cup-mass-g", type=float, default=None)
    parser.add_argument("--notes", default="")
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--demo", action="store_true", help="synthetic UI; opens no DDS")
    offline.add_argument("--replay", type=Path, help="offline JSONL replay; opens no DDS")
    parser.add_argument("--replay-rate", type=float, default=50.0)
    parser.add_argument("--no-replay-loop", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="check imports/schema only")
    parser.add_argument(
        "--headless-seconds",
        type=float,
        default=0.0,
        help="record automatically without a window (useful for passive smoke tests)",
    )
    parser.add_argument("--connect-timeout", type=float, default=20.0)
    parser.add_argument("--auto-record-seconds", type=float, default=0.0)
    parser.add_argument("--auto-close-seconds", type=float, default=0.0)
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    for name in ("pre_roll", "post_roll", "warmup", "max_age"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    if args.max_age <= 0:
        raise ValueError("--max-age must be positive")
    if args.post_roll > 10.0:
        raise ValueError("--post-roll cannot exceed 10 seconds")
    if args.replay_rate <= 0:
        raise ValueError("--replay-rate must be positive")
    if not 10.0 <= args.sample_hz <= 200.0:
        raise ValueError("--sample-hz must be between 10 and 200")
    if args.cup_mass_g is not None and not 0 <= args.cup_mass_g <= 5000:
        raise ValueError("--cup-mass-g must be between 0 and 5000")
    if args.headless_seconds < 0 or args.auto_record_seconds < 0 or args.auto_close_seconds < 0:
        raise ValueError("automatic durations cannot be negative")
    if 0 < args.headless_seconds < 1.0:
        raise ValueError("--headless-seconds must be zero or at least one second")
    if 0 < args.auto_record_seconds < 1.0:
        raise ValueError("--auto-record-seconds must be zero or at least one second")
    if args.connect_timeout <= 0:
        raise ValueError("--connect-timeout must be positive")


def selected_cup_mass_kg(args: argparse.Namespace) -> float:
    if args.cup_mass_g is not None:
        return float(args.cup_mass_g) / 1000.0
    return float(core.CUP_MASSES_KG[args.cup_state])


def base_episode_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "task_label": args.task,
        "collection_control_regime": args.collection_regime,
        "deployment_control_regime": "balanced_stand_plus_arm_sdk",
        "mechanical_support": args.mechanical_support,
        "controlled_joints": list(core.JOINT_NAMES_29[15:29]),
        "cup_state": args.cup_state,
        "cup_mass_kg": selected_cup_mass_kg(args),
        "operator_notes": args.notes,
    }


def validate_installation(args: argparse.Namespace) -> int:
    import numpy as np
    from PyQt5 import QtCore, QtWidgets  # noqa: F401
    from unitree_sdk2py.core.channel import ChannelSubscriber  # noqa: F401
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # noqa: F401

    if len(core.JOINT_NAMES_29) != 29 or tuple(core.ARM_ACTION_MASK_29) != (0,) * 15 + (1,) * 14:
        raise RuntimeError("joint mapping/action mask invariant failed")
    interface_status = "available"
    try:
        socket.if_nametoindex(args.iface)
    except OSError:
        interface_status = "not currently present"
    print(f"Validated NumPy {np.__version__} and PyQt5")
    print("Validated Unitree HG LowState subscriber bindings")
    print(f"Validated 29-joint mapping: legs 0-11, waist 12-14, arms 15-28")
    print(f"Validated arms-only training mask: {sum(core.ARM_ACTION_MASK_29)} controlled joints")
    print(f"Interface {args.iface}: {interface_status}")
    print(f"Output root: {args.output_root.expanduser()}")
    print("DDS topics read: rt/lowstate")
    print("DDS topics written: none")
    print("No DDS participant, network socket, robot command, or mode change was opened.")
    return 0


def make_source(args: argparse.Namespace, monitor: core.LowStateMonitor) -> Any:
    if args.demo:
        return core.SyntheticLowStateSource(monitor, rate_hz=args.replay_rate)
    if args.replay is not None:
        return core.ReplayLowStateSource(
            args.replay.expanduser().resolve(),
            monitor,
            rate_hz=args.replay_rate,
            loop=not args.no_replay_loop,
        )
    return core.DdsLowStateSource(args.iface, monitor)


def run_headless(
    args: argparse.Namespace,
    source: Any,
    monitor: core.LowStateMonitor,
    recorder: core.RecorderController,
) -> int:
    stop_requested = threading.Event()

    def handle_signal(*_unused: Any) -> None:
        stop_requested.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    source.start()
    try:
        deadline = time.monotonic() + args.connect_timeout
        while time.monotonic() < deadline and not stop_requested.is_set():
            health = monitor.status(max_age_s=args.max_age, warmup_seconds=args.warmup)
            if health["healthy"]:
                break
            stop_requested.wait(0.1)
        else:
            health = monitor.status(max_age_s=args.max_age, warmup_seconds=args.warmup)
            raise RuntimeError("LowState did not become healthy: " + "; ".join(health["reasons"]))

        path = recorder.start(base_episode_metadata(args))
        print(f"Recording PASSIVE episode: {path}")
        end = time.monotonic() + args.headless_seconds
        while time.monotonic() < end and not stop_requested.is_set():
            stop_requested.wait(min(0.1, max(0.0, end - time.monotonic())))
        recorder.request_stop(
            {
                "outcome": "aborted" if stop_requested.is_set() else "smoke_test",
                "interrupted": stop_requested.is_set(),
                "stop_reason": "signal" if stop_requested.is_set() else "requested_duration_complete",
            },
            post_roll_s=0.0 if stop_requested.is_set() else args.post_roll,
        )
        if not recorder.wait_until_idle(30.0):
            raise RuntimeError("recorder did not finish")
        state = recorder.state()
        if state["last_error"]:
            raise RuntimeError(state["last_error"])
        result = state["last_result"]
        print(
            f"Saved {result.sample_count} samples ({result.duration_s:.2f}s), "
            f"validation={result.validation_status}: {result.path}"
        )
        return 0
    finally:
        recorder.shutdown()
        source.close()


def restore_qt_plugin_path(QtCore: Any) -> None:
    plugins = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(plugins, "platforms")
    if "site-packages/cv2" in os.environ.get("QT_PLUGIN_PATH", ""):
        os.environ.pop("QT_PLUGIN_PATH", None)


def create_window_class(QtCore: Any, QtGui: Any, QtWidgets: Any):
    class Window(QtWidgets.QMainWindow):
        def __init__(
            self,
            args: argparse.Namespace,
            source: Any,
            monitor: core.LowStateMonitor,
            recorder: core.RecorderController,
        ) -> None:
            super().__init__()
            self.args = args
            self.source = source
            self.monitor = monitor
            self.recorder = recorder
            self.shutdown_done = False
            self.previous_recorder_state = "idle"
            self.auto_record_pending = args.auto_record_seconds > 0
            self.auto_record_deadline = 0.0
            self.setWindowTitle("G1 Expert Demonstration Recorder — PASSIVE")
            self.resize(1500, 920)
            self.setStyleSheet("QMainWindow{background:#101318;color:#e6edf3}")

            central = QtWidgets.QWidget()
            root = QtWidgets.QVBoxLayout(central)
            self.setCentralWidget(central)

            banner = QtWidgets.QLabel(
                "PASSIVE — rt/lowstate subscriber only — NO ROBOT COMMANDS / NO MODE CHANGES"
            )
            banner.setObjectName("passiveBanner")
            banner.setAlignment(QtCore.Qt.AlignCenter)
            banner.setStyleSheet(
                "background:#17351f;color:#7ee787;padding:10px;font-weight:bold;font-size:15px"
            )
            root.addWidget(banner)

            safety = QtWidgets.QLabel(
                "Whole-body Zero Torque requires the robot to be carried by a harness or rigid "
                "support. This recorder does not enable Zero Torque or Damp."
            )
            safety.setWordWrap(True)
            safety.setStyleSheet(
                "background:#3b2f0b;color:#ffd866;padding:8px;border:1px solid #8a6d1d"
            )
            root.addWidget(safety)

            health_layout = QtWidgets.QHBoxLayout()
            self.connection_label = self._status_card("LOWSTATE", "waiting")
            self.rate_label = self._status_card("RATE", "0.0 Hz")
            self.age_label = self._status_card("AGE", "—")
            self.mode_label = self._status_card("RAW MODES", "—")
            self.writer_label = self._status_card("RECORDER", "idle")
            for widget in (
                self.connection_label,
                self.rate_label,
                self.age_label,
                self.mode_label,
                self.writer_label,
            ):
                health_layout.addWidget(widget, 1)
            root.addLayout(health_layout)

            splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            root.addWidget(splitter, 1)

            self.table = QtWidgets.QTableWidget(29, 10)
            self.table.setHorizontalHeaderLabels(
                ("ID", "Joint", "q rad", "q deg", "dq rad/s", "ddq", "tau_est", "Temp °", "V", "State")
            )
            self.table.verticalHeader().setVisible(False)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.setAlternatingRowColors(True)
            self.table.setStyleSheet(
                "QTableWidget{background:#12171d;color:#d7dde5;alternate-background-color:#171d24;"
                "gridline-color:#30363d} QHeaderView::section{background:#21262d;color:#e6edf3;padding:5px}"
            )
            self._initialize_table(QtGui)
            header = self.table.horizontalHeader()
            header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
            for column in range(10):
                if column != 1:
                    header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
            splitter.addWidget(self.table)

            right = QtWidgets.QWidget()
            right_layout = QtWidgets.QVBoxLayout(right)
            splitter.addWidget(right)
            splitter.setSizes([980, 500])

            imu_group = QtWidgets.QGroupBox("Pelvis IMU and acquisition health")
            imu_group.setStyleSheet(self._group_style())
            imu_layout = QtWidgets.QVBoxLayout(imu_group)
            self.imu_label = QtWidgets.QLabel("Waiting for rt/lowstate")
            self.imu_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self.imu_label.setStyleSheet(
                "background:#161b22;color:#d7dde5;padding:10px;font-family:monospace;font-size:13px"
            )
            imu_layout.addWidget(self.imu_label)
            right_layout.addWidget(imu_group)

            recording_group = QtWidgets.QGroupBox("Expert episode")
            recording_group.setStyleSheet(self._group_style())
            form = QtWidgets.QFormLayout(recording_group)
            task_label = QtWidgets.QLabel(args.task)
            task_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            form.addRow("Task", task_label)

            self.regime_combo = QtWidgets.QComboBox()
            self.regime_combo.addItems(COLLECTION_REGIMES)
            self.regime_combo.setCurrentText(args.collection_regime)
            form.addRow("Collection mode", self.regime_combo)

            self.support_combo = QtWidgets.QComboBox()
            self.support_combo.addItems(SUPPORT_OPTIONS)
            self.support_combo.setCurrentText(args.mechanical_support)
            form.addRow("Mechanical support", self.support_combo)

            self.cup_combo = QtWidgets.QComboBox()
            self.cup_combo.addItems(tuple(core.CUP_MASSES_KG))
            self.cup_combo.setCurrentText(args.cup_state)
            self.cup_combo.currentTextChanged.connect(self._cup_state_changed)
            form.addRow("Cup state", self.cup_combo)

            self.mass_spin = QtWidgets.QDoubleSpinBox()
            self.mass_spin.setRange(0.0, 5000.0)
            self.mass_spin.setDecimals(1)
            self.mass_spin.setSuffix(" g")
            self.mass_spin.setValue(selected_cup_mass_kg(args) * 1000.0)
            form.addRow("Cup mass", self.mass_spin)

            self.outcome_combo = QtWidgets.QComboBox()
            self.outcome_combo.addItems(("unlabeled", "success", "failure", "aborted"))
            form.addRow("Outcome at Stop", self.outcome_combo)

            self.notes_edit = QtWidgets.QPlainTextEdit(args.notes)
            self.notes_edit.setPlaceholderText("Operator notes for this episode")
            self.notes_edit.setMaximumHeight(70)
            form.addRow("Notes", self.notes_edit)

            self.record_button = QtWidgets.QPushButton("Start recording")
            self.record_button.setObjectName("recordToggle")
            self.record_button.setEnabled(False)
            self.record_button.setMinimumHeight(48)
            self.record_button.clicked.connect(self.toggle_recording)
            self._style_start_button()
            form.addRow(self.record_button)
            right_layout.addWidget(recording_group)

            marker_group = QtWidgets.QGroupBox("Phase markers")
            marker_group.setStyleSheet(self._group_style())
            marker_layout = QtWidgets.QGridLayout(marker_group)
            self.marker_buttons: list[Any] = []
            for index, phase in enumerate(PHASES):
                button = QtWidgets.QPushButton(phase.replace("_", " ").title())
                button.setEnabled(False)
                button.clicked.connect(lambda _checked=False, value=phase: self.mark_phase(value))
                marker_layout.addWidget(button, index // 2, index % 2)
                self.marker_buttons.append(button)
            right_layout.addWidget(marker_group)

            self.recording_status = QtWidgets.QLabel(
                "Start is enabled after two seconds of fresh, valid LowState data."
            )
            self.recording_status.setWordWrap(True)
            self.recording_status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self.recording_status.setStyleSheet(
                "background:#161b22;color:#9da7b3;padding:10px;border:1px solid #30363d"
            )
            right_layout.addWidget(self.recording_status)
            right_layout.addStretch(1)

            self.statusBar().showMessage("Starting passive subscriber")
            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(50)
            self.timer.timeout.connect(self.refresh)
            self.timer.start()

        @staticmethod
        def _group_style() -> str:
            return (
                "QGroupBox{color:#d7dde5;border:1px solid #30363d;margin-top:8px;"
                "padding-top:10px;font-weight:bold}"
            )

        def _status_card(self, title: str, value: str) -> Any:
            label = QtWidgets.QLabel(f"{title}\n{value}")
            label.setAlignment(QtCore.Qt.AlignCenter)
            label.setStyleSheet(
                "background:#161b22;color:#9da7b3;padding:8px;border:1px solid #30363d;"
                "font-family:monospace;font-weight:bold"
            )
            return label

        def _initialize_table(self, QtGuiModule: Any) -> None:
            group_colors = {
                "left_leg": QtGuiModule.QColor(29, 45, 64),
                "right_leg": QtGuiModule.QColor(35, 39, 64),
                "waist": QtGuiModule.QColor(62, 51, 21),
                "left_arm": QtGuiModule.QColor(27, 57, 39),
                "right_arm": QtGuiModule.QColor(56, 31, 45),
            }
            index_to_group = {
                index: group for group, indices in core.JOINT_GROUPS.items() for index in indices
            }
            for row, name in enumerate(core.JOINT_NAMES_29):
                values = (str(row), name, "—", "—", "—", "—", "—", "—", "—", "—")
                for column, value in enumerate(values):
                    item = QtWidgets.QTableWidgetItem(value)
                    item.setBackground(group_colors[index_to_group[row]])
                    if row >= 15:
                        item.setForeground(QtGuiModule.QColor(126, 231, 135))
                    self.table.setItem(row, column, item)

        def _style_start_button(self) -> None:
            self.record_button.setText("Start recording")
            self.record_button.setStyleSheet(
                "QPushButton{background:#1f6f3f;color:white;font-weight:bold;font-size:16px;"
                "border:1px solid #3fb950;border-radius:4px}"
                "QPushButton:disabled{background:#30363d;color:#8b949e;border-color:#484f58}"
            )

        def _style_stop_button(self) -> None:
            self.record_button.setText("Stop & Save")
            self.record_button.setStyleSheet(
                "QPushButton{background:#9e2a2b;color:white;font-weight:bold;font-size:16px;"
                "border:1px solid #f85149;border-radius:4px}"
            )

        def _cup_state_changed(self, state: str) -> None:
            self.mass_spin.setValue(core.CUP_MASSES_KG[state] * 1000.0)

        def _metadata_at_start(self) -> dict[str, Any]:
            return {
                "task_label": self.args.task,
                "collection_control_regime": self.regime_combo.currentText(),
                "deployment_control_regime": "balanced_stand_plus_arm_sdk",
                "mechanical_support": self.support_combo.currentText(),
                "controlled_joints": list(core.JOINT_NAMES_29[15:29]),
                "cup_state": self.cup_combo.currentText(),
                "cup_mass_kg": self.mass_spin.value() / 1000.0,
                "operator_notes_at_start": self.notes_edit.toPlainText().strip(),
            }

        def _metadata_at_stop(self) -> dict[str, Any]:
            return {
                "outcome": self.outcome_combo.currentText(),
                "interrupted": False,
                "operator_notes": self.notes_edit.toPlainText().strip(),
                "cup_state_at_stop": self.cup_combo.currentText(),
                "cup_mass_kg_at_stop": self.mass_spin.value() / 1000.0,
            }

        def _set_metadata_enabled(self, enabled: bool) -> None:
            for widget in (
                self.regime_combo,
                self.support_combo,
                self.cup_combo,
                self.mass_spin,
            ):
                widget.setEnabled(enabled)

        def toggle_recording(self) -> None:
            state = self.recorder.state()["state"]
            if state == "idle":
                try:
                    path = self.recorder.start(self._metadata_at_start())
                except (OSError, RuntimeError, ValueError) as exc:
                    QtWidgets.QMessageBox.warning(self, "Recording not started", str(exc))
                    return
                self._set_metadata_enabled(False)
                self._style_stop_button()
                self.record_button.setEnabled(True)
                for button in self.marker_buttons:
                    button.setEnabled(True)
                self.recording_status.setText(f"Recording to {path}")
            elif state == "recording":
                try:
                    self.recorder.request_stop(self._metadata_at_stop())
                except RuntimeError as exc:
                    self.recording_status.setText(str(exc))
                    return
                self.record_button.setText("Finalizing …")
                self.record_button.setEnabled(False)
                for button in self.marker_buttons:
                    button.setEnabled(False)

        def mark_phase(self, phase: str) -> None:
            if self.recorder.mark(phase):
                self.recording_status.setText(f"Marked phase: {phase}")

        def _update_table(self, sample: dict[str, Any]) -> None:
            motors = sample["lowstate"]["motor_state"]
            for row in range(29):
                motor = motors[row]
                temperature = max(int(value) for value in motor["temperature"])
                values = (
                    str(row),
                    core.JOINT_NAMES_29[row],
                    f"{motor['q']:+.4f}",
                    f"{math.degrees(motor['q']):+.2f}",
                    f"{motor['dq']:+.4f}",
                    f"{motor['ddq']:+.3f}",
                    f"{motor['tau_est']:+.3f}",
                    str(temperature),
                    f"{motor['voltage']:.1f}",
                    f"m={motor['mode']} s={motor['motorstate']}",
                )
                for column, value in enumerate(values):
                    self.table.item(row, column).setText(value)

        def _update_imu(self, health: dict[str, Any]) -> None:
            sample = health["latest"]
            if sample is None:
                self.imu_label.setText("Waiting for rt/lowstate")
                return
            lowstate = sample["lowstate"]
            imu = lowstate["imu"]
            q = imu["quaternion_wxyz"]
            gyro = imu["gyroscope_rad_s"]
            accel = imu["accelerometer_m_s2"]
            rpy_deg = [math.degrees(value) for value in imu["rpy_rad"]]
            motors = lowstate["motor_state"][:29]
            max_dq = max(abs(float(motor["dq"])) for motor in motors)
            max_tau = max(abs(float(motor["tau_est"])) for motor in motors)
            max_temp = max(max(int(value) for value in motor["temperature"]) for motor in motors)
            q_norm = math.sqrt(sum(value * value for value in q))
            self.imu_label.setText(
                f"tick             {lowstate['tick']}\n"
                f"quaternion wxyz  {q[0]:+.5f} {q[1]:+.5f} {q[2]:+.5f} {q[3]:+.5f}\n"
                f"quaternion norm  {q_norm:.5f}\n"
                f"gyro rad/s       {gyro[0]:+.3f} {gyro[1]:+.3f} {gyro[2]:+.3f}\n"
                f"accel m/s²       {accel[0]:+.3f} {accel[1]:+.3f} {accel[2]:+.3f}\n"
                f"RPY degrees      {rpy_deg[0]:+.2f} {rpy_deg[1]:+.2f} {rpy_deg[2]:+.2f}\n"
                f"max |dq|         {max_dq:.3f} rad/s\n"
                f"max |tau_est|    {max_tau:.3f} N·m (estimated)\n"
                f"max temperature  {max_temp} raw °C\n"
                f"callback errors  {health['conversion_errors']}"
            )

        def refresh(self) -> None:
            health = self.monitor.status(
                max_age_s=self.args.max_age, warmup_seconds=self.args.warmup
            )
            recorder_state = self.recorder.state()
            state = recorder_state["state"]
            if health["latest"] is not None:
                self._update_table(health["latest"])
            self._update_imu(health)

            if health["healthy"]:
                self.connection_label.setText("LOWSTATE\nHEALTHY")
                self.connection_label.setStyleSheet(
                    "background:#17351f;color:#7ee787;padding:8px;border:1px solid #3fb950;"
                    "font-family:monospace;font-weight:bold"
                )
            else:
                self.connection_label.setText("LOWSTATE\n" + (" / ".join(health["reasons"]) or "waiting"))
                self.connection_label.setStyleSheet(
                    "background:#3b2020;color:#ff7b72;padding:8px;border:1px solid #f85149;"
                    "font-family:monospace;font-weight:bold"
                )
            self.rate_label.setText(f"RATE\n{health['rate_hz']:.1f} Hz")
            age_text = "—" if health["age_s"] is None else f"{health['age_s'] * 1000:.1f} ms"
            self.age_label.setText(f"AGE\n{age_text}")
            latest = health["latest"]
            mode_text = "—" if latest is None else (
                f"pr={latest['lowstate']['mode_pr']} machine={latest['lowstate']['mode_machine']}"
            )
            self.mode_label.setText(f"RAW MODES\n{mode_text}")
            writer = recorder_state["writer"]
            writer_text = state
            if writer is not None:
                writer_text += f" · {writer['written_samples']} rows · drops {writer['queue_drops']}"
            self.writer_label.setText(f"RECORDER\n{writer_text}")

            if state == "idle":
                self.record_button.setEnabled(bool(health["healthy"]))
                if self.previous_recorder_state != "idle":
                    self._style_start_button()
                    self._set_metadata_enabled(True)
                    for button in self.marker_buttons:
                        button.setEnabled(False)
                    result = recorder_state["last_result"]
                    error = recorder_state["last_error"]
                    if error:
                        self.recording_status.setText(f"Save failed; partial episode retained: {error}")
                    elif result is not None:
                        self.recording_status.setText(
                            f"Saved {result.sample_count} samples ({result.duration_s:.2f}s), "
                            f"validation={result.validation_status}: {result.path}"
                        )
            elif state == "recording":
                self.record_button.setEnabled(True)
            else:
                self.record_button.setEnabled(False)

            if self.auto_record_pending and health["healthy"] and state == "idle":
                self.auto_record_pending = False
                self.toggle_recording()
                if self.recorder.state()["state"] == "recording":
                    self.auto_record_deadline = time.monotonic() + self.args.auto_record_seconds
            if (
                self.auto_record_deadline > 0
                and time.monotonic() >= self.auto_record_deadline
                and self.recorder.state()["state"] == "recording"
            ):
                self.auto_record_deadline = 0.0
                self.toggle_recording()

            self.previous_recorder_state = state
            self.statusBar().showMessage(
                f"iface {self.args.iface} · read rt/lowstate · write DDS none · "
                f"29 observed / 14 arm actions"
            )

        def shutdown(self) -> None:
            if self.shutdown_done:
                return
            self.shutdown_done = True
            self.timer.stop()
            self.recorder.shutdown()
            self.source.close()

        def closeEvent(self, event: Any) -> None:  # noqa: N802
            self.shutdown()
            event.accept()

    return Window


def main() -> int:
    args = build_parser().parse_args()
    try:
        validate_arguments(args)
        if args.validate_only:
            return validate_installation(args)

        monitor = core.LowStateMonitor(sample_rate_hz=args.sample_hz)
        store = core.EpisodeStore(args.output_root, args.task, args.iface)
        recorder = core.RecorderController(
            monitor,
            store,
            pre_roll_s=args.pre_roll,
            post_roll_s=args.post_roll,
            warmup_s=args.warmup,
            max_age_s=args.max_age,
        )
        source = make_source(args, monitor)
        if args.headless_seconds > 0:
            return run_headless(args, source, monitor, recorder)

        from PyQt5 import QtCore, QtGui, QtWidgets

        restore_qt_plugin_path(QtCore)
        app = QtWidgets.QApplication(sys.argv)
        Window = create_window_class(QtCore, QtGui, QtWidgets)
        window = Window(args, source, monitor, recorder)
        app.aboutToQuit.connect(window.shutdown)
        signal.signal(signal.SIGINT, lambda *_: app.quit())
        source.start()
        window.show()
        if args.auto_close_seconds > 0:
            QtCore.QTimer.singleShot(int(args.auto_close_seconds * 1000), app.quit)
        return int(app.exec())
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
