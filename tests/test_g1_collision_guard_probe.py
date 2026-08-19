import importlib
from pathlib import Path
import sys


def load_module():
    sys.modules.pop("g1_collision_guard_probe", None)
    return importlib.import_module("g1_collision_guard_probe")


def test_import_and_help_are_command_side_effect_free(capsys):
    before = set(sys.modules)
    module = load_module()
    added = set(sys.modules) - before
    assert "rclpy" not in added
    assert not any(name.startswith("unitree_sdk2py") for name in added)
    assert module.main(["--duration", "1", "--ack", "wrong"]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_probe_source_contains_no_command_path():
    module = load_module()
    source = Path(module.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "SetVelocity",
        "SportClient",
        "LocoClient",
        "ChannelPublisher",
        "LowCmd_",
        "MotionSwitcherClient",
        "CommandOwnerLock",
    ):
        assert forbidden not in source
    assert "source.collision_guard(" in source
    assert '"robot_commands_created": False' in source


def test_environment_refusal_is_concise_and_points_to_clean_wrapper(
    monkeypatch, capsys
):
    module = load_module()

    def refuse_environment():
        raise module.follower.SafetyAbort(
            "ROS_LOCALHOST_ONLY='0'; expected '1'"
        )

    monkeypatch.setattr(
        module.follower, "_configure_local_ros_environment", refuse_environment
    )
    assert module.main(
        [
            "--duration",
            "1",
            "--ack",
            module.ACKNOWLEDGEMENT,
        ]
    ) == 2
    output = capsys.readouterr().out
    assert "[REFUSED]" in output
    assert "run_collision_guard_probe_clean_env.sh" in output
    assert "Traceback" not in output


def test_clean_wrapper_sets_exact_local_ros_environment_and_is_passive():
    wrapper = Path(__file__).resolve().parents[1] / "run_collision_guard_probe_clean_env.sh"
    source = wrapper.read_text(encoding="utf-8")
    assert "export ROS_LOCALHOST_ONLY=1" in source
    assert "export ROS_DOMAIN_ID=99" in source
    assert "export ROS2_DISABLE_DAEMON=1" in source
    assert "export RMW_IMPLEMENTATION=rmw_fastrtps_cpp" in source
    assert "set +u\nsource \"$ROS_SETUP\"" in source
    assert "source \"$WORKSPACE_SETUP\"\nset -u" in source
    assert 'g1_collision_guard_probe.py" "$@"' in source
    for forbidden in (
        "keyboard_controller.py",
        "g1_continuous_path_follower.py",
        "/api/sport/request",
        "/rt/lowcmd",
        "SportClient",
    ):
        assert forbidden not in source
