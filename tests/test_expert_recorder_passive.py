from __future__ import annotations

import ast
from pathlib import Path
import unittest

import expert_recorder_core as recorder


ROOT = Path(__file__).resolve().parents[1]
RECORDER_FILES = (ROOT / "expert_recorder_core.py", ROOT / "g1_expert_recorder.py")


class PassiveRecorderTests(unittest.TestCase):
    def test_recorder_has_only_the_lowstate_topic(self) -> None:
        topics: set[str] = set()
        for path in RECORDER_FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value.startswith("rt/"):
                        topics.add(node.value)
        self.assertEqual(topics, {"rt/lowstate"})
        self.assertEqual(recorder.LOWSTATE_TOPIC, "rt/lowstate")

    def test_no_command_capable_sdk_symbol_or_call(self) -> None:
        banned_symbols = {
            "ChannelPublisher",
            "LowCmd_",
            "LocoClient",
            "SportClient",
            "MotionSwitcherClient",
            "ZeroTorque",
            "Damp",
            "Move",
            "ReleaseMode",
        }
        banned_calls = {"eval", "exec", "compile", "__import__"}
        found: set[str] = set()
        for path in RECORDER_FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in banned_symbols | banned_calls:
                    found.add(node.id)
                if isinstance(node, ast.Attribute) and node.attr in banned_symbols | {"Write"}:
                    found.add(node.attr)
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(
                    "unitree_sdk2py"
                ):
                    imported = {alias.name for alias in node.names}
                    allowed = {"ChannelFactoryInitialize", "ChannelSubscriber", "LowState_"}
                    found.update(imported - allowed)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    modules = []
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif node.module:
                        modules = [node.module]
                    if any(module == "subprocess" or module.startswith("subprocess.") for module in modules):
                        found.add("subprocess")
        self.assertEqual(found, set())

    def test_safety_manifest_contract(self) -> None:
        self.assertEqual(recorder.ARM_ACTION_MASK_29, (0,) * 15 + (1,) * 14)
        self.assertEqual(sum(recorder.ARM_ACTION_MASK_29), 14)
        self.assertEqual(recorder.RAW_MOTOR_COUNT, 35)
        self.assertEqual(recorder.G1_29_DOF, 29)


if __name__ == "__main__":
    unittest.main()

