import importlib
import subprocess
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast

import pygame
import pytest
import torch
from pygame._sdl2 import controller

try:
    import agx
    from agxPythonModules.utils.callbacks import KeyboardCallback
except Exception as exception:
    raise RuntimeError(
        f"AGX Dynamics bindings are required for tests in {Path(__file__).name}. "
        "Install AGX and ensure the environment is configured."
    ) from exception

from agxcave.agxenvs.assets.articulation_cfg import ArticulationCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.kinematic_chain_cfg import KinematicChainCfg
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg, TerminationsCfg
from agxcave.agxenvs.managers.teleoperation_manager import TeleoperationManager
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg, TerminationTermCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointActionCfg,
    BinaryJointPositionActionCfg,
    BoomTipPositionActionCfg,
    BoomTipVelocityActionCfg,
    JointActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
)
from agxcave.agxenvs.mdp.actions.boom_tip_actions import BoomTipPositionAction, BoomTipVelocityAction
from agxcave.agxenvs.mdp.actions.binary_joint_actions import BinaryJointAction
from agxcave.agxenvs.scene.interactive_scene_cfg import InteractiveSceneCfg
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.ui.teleoperation import (
    Button,
    JoystickControlCfg,
    Key,
    KeyboardControlCfg,
    TeleoperationControlCfg,
    ThumbstickAxis,
    Trigger,
)
from agxcave.agxenvs.ui.teleoperation.joystick.buttons import RESERVED_BUTTONS
from agxcave.agxenvs.ui.teleoperation.joystick.control import Joystick, JoystickMappingContext
from agxcave.agxenvs.ui.teleoperation.joystick.mapping import (
    JoystickPoseMapping,
    JoystickPositionActionMapping,
    JoystickScalarActionThumbstickMapping,
    JoystickScalarActionButtonMapping,
    JoystickScalarActionHatMapping,
    JoystickScaleModifierMapping,
)
from agxcave.agxenvs.ui.teleoperation.joystick.mapping_cfg import JoystickScalarActionThumbstickMappingCfg
from agxcave.agxenvs.ui.teleoperation.keyboard.control import KeyboardMappingContext
from agxcave.agxenvs.ui.teleoperation.keyboard.keys import RESERVED_KEYS
from agxcave.agxenvs.ui.teleoperation.keyboard.mapping import (
    KeyboardBinaryActionMapping,
    KeyboardScalarActionMapping,
    KeyboardScaleModifierMapping,
)
from agxcave.agxenvs.ui.teleoperation.mapping import (
    CylindricalActionMapping,
    PositionActionMapping,
    ScalarActionMapping,
)
from agxcave.agxenvs.utils import agx_math
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxtasks.manipulation.lift.config.franka.joint_position_env_cfg import (
    FRANKA_ARM_DEFAULTS,
    FRANKA_ARM_JOINTS,
)


# The installed agxRender dispatcher consumes these letters and function keys,
# including its modifier shortcuts and mouse-assisted controls.
_AGX_RENDER_SHORTCUT_KEYS = {
    "a",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "l",
    "m",
    "o",
    "p",
    "q",
    "r",
    "s",
    "w",
    "z",
    *(str(number) for number in range(10)),
    KeyboardCallback.KEY_F1,
    KeyboardCallback.KEY_F2,
    KeyboardCallback.KEY_F3,
    KeyboardCallback.KEY_F4,
    KeyboardCallback.KEY_F5,
    KeyboardCallback.KEY_F6,
    KeyboardCallback.KEY_F7,
    KeyboardCallback.KEY_F10,
    KeyboardCallback.KEY_F12,
}


def test_default_task_keyboard_mappings_avoid_viewer_shortcuts():
    import agxcave.agxtasks  # noqa: F401
    from agxcave.agxtasks.registry import iter_registered_task_specs

    entry_points = {
        spec.kwargs["teleoperation_cfg_entry_point"]
        for spec in iter_registered_task_specs()
        if "teleoperation_cfg_entry_point" in spec.kwargs
    }
    # Exercise the available Cartesian log-grasping config as well as the
    # registered boom-tip variant.
    entry_points.add("agxcave.agxtasks.forwarder.log_grasping.config.task_space_teleoperation_cfg")
    assert len(entry_points) >= 10

    def mapping_keys(mapping):
        if isinstance(mapping, KeyboardControlCfg.ScalarActionMappingCfg):
            yield mapping.key_increase
            yield mapping.key_decrease
        elif isinstance(
            mapping, (KeyboardControlCfg.BinaryActionMappingCfg, KeyboardControlCfg.ScaleModifierMappingCfg)
        ):
            yield mapping.key
        else:
            for value in vars(mapping).values():
                if isinstance(value, KeyboardControlCfg.ScalarActionMappingCfg):
                    yield from mapping_keys(value)

    # Preserve approved plain-key layouts in the default embedded viewer.
    # The default viewer has no scene-file list. Its modifier shortcuts can still fire.
    accepted_overlaps = {
        "agxcave.agxtasks.WARA.config.joint_space_teleoperation_cfg": set("12345678o"),
        "agxcave.agxtasks.WARA.config.task_space_pose_teleoperation_cfg": set("lo0"),
        "agxcave.agxtasks.excavator.teleoperation_cfg": set("1234567890"),
        "agxcave.agxtasks.forwarder.teleoperation_cfg": set("12345678"),
        "agxcave.agxtasks.forwarder.log_grasping.config.boom_tip_teleoperation_cfg": set("123456"),
        "agxcave.agxtasks.forwarder.log_grasping.config.task_space_teleoperation_cfg": set("123456"),
        "agxcave.agxtasks.manipulation.lift.config.franka.teleoperation_cfg": set("12345678op"),
        "agxcave.agxtasks.manipulation.lift.config.gofa.joint_space_teleoperation_cfg": set("12345678op"),
        "agxcave.agxtasks.manipulation.lift.config.gofa.task_space_position_teleoperation_cfg": set("123456op"),
        "agxcave.agxtasks.manipulation.lift.config.gofa.task_space_pose_teleoperation_cfg": set("0123456op"),
    }
    # Keep the shared A/Q/T controls. Right-mouse flight claims A/Q and
    # Shift+Q can still reach the quit binding until AGX fixes its event routing.
    assert {key.value for key in RESERVED_KEYS} == {"a", "q", "t"}
    arrow_owners = set()
    for entry_point in sorted(entry_points):
        cfg = importlib.import_module(entry_point).KeyboardTeleoperationCfg().keyboard_control
        context = KeyboardMappingContext()
        blocked_keys = _AGX_RENDER_SHORTCUT_KEYS - accepted_overlaps.get(entry_point, set())
        for mapping in (*cfg.action_mappings.values(), *cfg.modifier_mappings.values()):
            keys = list(mapping_keys(mapping))
            assert keys, (entry_point, mapping)
            for key in keys:
                assert key.value not in blocked_keys, (entry_point, key)
                context.reserve_key(key)
                if key in (Key.KEY_UP, Key.KEY_DOWN):
                    arrow_owners.add(entry_point)

    assert arrow_owners == {
        "agxcave.agxtasks.WARA.config.task_space_pose_teleoperation_cfg",
        "agxcave.agxtasks.forwarder.teleoperation_cfg",
    }


def test_h1_keyboard_command_defaults_avoid_simultaneous_viewer_shortcuts():
    from agxcave.agxtasks.locomotion.config.unitree_h1.command_play_cfg import CommandPlayCfg

    cfg = CommandPlayCfg().keyboard_command_control
    keys = [
        cfg.reset_key,
        *(key for mapping in cfg.command_mappings.values() for key in (mapping.key_positive, mapping.key_negative)),
    ]
    assert len(keys) == len(set(keys))
    # agxRender uses A/D for camera flight while right mouse is held and
    # suppresses forwarding those keys to the task for that mouse state.
    lateral = cfg.command_mappings["lin_vel_y"]
    assert (lateral.key_positive, lateral.key_negative) == ("a", "d")
    assert _AGX_RENDER_SHORTCUT_KEYS.isdisjoint(set(keys) - {"a", "d"})


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_pygame_is_imported_only_when_joystick_is_constructed():
    """Asserts that pygame is lazily loaded."""

    script = """
import sys

import agxcave.agxenvs.ui.teleoperation

assert "pygame" not in sys.modules

from agxcave.agxenvs.ui.teleoperation.joystick.control import Joystick

try:
    Joystick()
except RuntimeError as exception:
    assert str(exception) == "Please connect a joystick/gamepad"

assert "pygame" in sys.modules
"""

    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("pause_key", [Key.KEY_END, Key.KEY_B])
def test_keyboard_pause_uses_native_events_and_ignores_key_repeat(
    mock_manager_based_env_with_single_action, monkeypatch, pause_key
):
    bindings = {}

    def bind(name, key, callback, mode=None):
        bindings[name] = (key, callback, mode)

    monkeypatch.setattr(KeyboardCallback, "bind", bind)
    cfg = KeyboardControlCfg(
        pause_key=pause_key,
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_1, key_decrease=Key.KEY_2)
        },
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    key, callback, mode = bindings["pause_simulation"]
    assert key == pause_key.value
    assert mode == KeyboardCallback.Mode.NATIVE
    assert bindings["close_app"][2] == KeyboardCallback.Mode.NATIVE
    assert bindings["terminate_episode"][2] == KeyboardCallback.Mode.NATIVE
    assert not control.is_paused()
    callback(MockKeyboardEvent(True))
    callback(MockKeyboardEvent(True))
    assert control.is_paused()
    assert any("Resume simulation" in line for line in control.get_info())
    control._on_toggle_enabled(MockKeyboardEvent(True))
    assert control.is_paused()
    callback(MockKeyboardEvent(False))
    callback(MockKeyboardEvent(True))
    assert not control.is_paused()
    callback(MockKeyboardEvent(False))
    callback(MockKeyboardEvent(True))
    control.reset()
    assert not control.is_paused()


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_keyboard_pause_captures_quick_taps_and_held_input(mock_manager_based_env_with_single_action, monkeypatch):
    dispatcher = KeyboardCallback()

    def bind(name, key, callback, mode=KeyboardCallback.Mode.EXTENDED):
        dispatcher.bindings[name] = KeyboardCallback.Data(name, key, 0, callback, mode)
        dispatcher.key_name_bindings[key] = name

    monkeypatch.setattr(KeyboardCallback, "bind", bind)
    cfg = KeyboardControlCfg(
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_1, key_decrease=Key.KEY_2)
        }
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    # Dispatch both events without a simulation update between them.
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, True)
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, False)
    assert control.is_paused()
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, True)
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, True)
    assert not control.is_paused()
    control.reset()
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, True)
    assert not control.is_paused()
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, False)
    dispatcher.keyboard(Key.KEY_END.value, 0, 0, 0, True)
    assert control.is_paused()


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("pause_key", [None, Key.KEY_B])
def test_keyboard_pause_configuration_frees_default_key(
    mock_manager_based_env_with_single_action, monkeypatch, pause_key
):
    bindings = {}

    def bind(name, key, callback, mode=None):
        bindings[name] = (key, callback, mode)

    monkeypatch.setattr(KeyboardCallback, "bind", bind)
    assert TeleoperationControlCfg().pause_key == Key.KEY_END
    cfg = KeyboardControlCfg(
        pause_key=pause_key,
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_END, key_decrease=Key.KEY_Z)
        },
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    pause_info = [line for line in control.get_info() if "Pause simulation" in line]
    if pause_key is None:
        assert "pause_simulation" not in bindings
        assert not pause_info
    else:
        assert bindings["pause_simulation"][0] == pause_key.value
        assert len(pause_info) == 1
        assert pause_info[0].endswith(pause_key.name)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("pause_key", [Key.KEY_END, Key.KEY_B])
@pytest.mark.parametrize("mapping_kind", ["action", "modifier"])
def test_configured_pause_key_cannot_be_mapped(mock_manager_based_env_with_single_action, pause_key, mapping_kind):
    cfg = KeyboardControlCfg(
        pause_key=pause_key,
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=pause_key if mapping_kind == "action" else Key.KEY_1,
                key_decrease=Key.KEY_2,
            )
        },
        modifier_mappings=(
            {"slow_motion": KeyboardControlCfg.ScaleModifierMappingCfg(key=pause_key)}
            if mapping_kind == "modifier"
            else {}
        ),
    )
    with pytest.raises(ValueError, match="already mapped"):
        cfg.class_type(mock_manager_based_env_with_single_action, cfg)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_teleoperation_manager_reports_pause_even_when_human_control_is_disabled(
    mock_manager_based_env_with_single_action,
):
    from types import SimpleNamespace

    cfg = KeyboardControlCfg(
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_1, key_decrease=Key.KEY_2)
        }
    )
    env = SimpleNamespace(
        action_manager=mock_manager_based_env_with_single_action.action_manager,
        app=object(),
        device="cpu",
    )
    manager = TeleoperationManager(SimpleNamespace(keyboard=cfg), cast(ManagerBasedEnv, env))
    control = manager._devices["keyboard"]
    control._on_pause(MockKeyboardEvent(True))
    action, info = manager.compute()
    assert action is None
    assert info["teleop_paused"]
    assert any("Resume simulation" in line for line in info["keybind_info"])
    control._on_pause(MockKeyboardEvent(False))
    control._on_pause(MockKeyboardEvent(True))
    _, info = manager.compute()
    assert not info["teleop_paused"]


@pytest.mark.parametrize("pause_key", [None, Key.KEY_END])
def test_joystick_pause_toggles_once_per_press(mock_manager_based_env_with_single_action, monkeypatch, pause_key):
    cfg = JoystickControlCfg(
        pause_key=pause_key,
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(button_y=40),
        pause_button=Button.TRIANGLE,
        action_mappings={"action": JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_X)},
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    joystick = control._context.joystick
    down = pygame.CONTROLLERBUTTONDOWN if joystick._is_controller else pygame.JOYBUTTONDOWN
    up = pygame.CONTROLLERBUTTONUP if joystick._is_controller else pygame.JOYBUTTONUP
    button_index = joystick._get_button_index(Button.TRIANGLE)

    def event(kind, instance_id=7, button=button_index):
        return pygame.event.Event(kind, button=button, instance_id=instance_id)

    assert not control.is_paused()
    # A complete tap in one SDL batch must still pause.
    monkeypatch.setattr(pygame.event, "get", lambda: [event(down), event(up)])
    control.get_action()
    assert control.is_paused()
    # Events from another gamepad or another button do not change pause state.
    monkeypatch.setattr(pygame.event, "get", lambda: [event(down, instance_id=8), event(down, button=123)])
    control.get_action()
    assert control.is_paused()
    # A held button supplies one down event, not one toggle per update.
    monkeypatch.setattr(pygame.event, "get", lambda: [event(down)])
    control.get_action()
    assert not control.is_paused()
    monkeypatch.setattr(pygame.event, "get", lambda: [])
    control.get_action()
    assert not control.is_paused()
    # Each separate press in the same batch toggles once.
    monkeypatch.setattr(pygame.event, "get", lambda: [event(up), event(down), event(up), event(down), event(up)])
    control.get_action()
    assert not control.is_paused()
    with pytest.raises(ValueError, match="already mapped"):
        joystick.reserve_button(Button.Y, cfg.joystick_naming_convention)


@pytest.mark.parametrize(
    "device,mock_controller",
    [("keyboard", True), ("joystick", True), ("joystick", False)],
    indirect=["mock_controller"],
)
@pytest.mark.parametrize("mapping_kind", ["binary", "scalar"])
def test_mapped_quick_taps_work_while_paused(
    mock_manager_based_env_with_single_action, keyboard_dispatcher, device, mapping_kind
):
    from types import SimpleNamespace

    if device == "keyboard":
        action_cfg = (
            KeyboardControlCfg.BinaryActionMappingCfg(key=Key.KEY_1)
            if mapping_kind == "binary"
            else KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1, key_decrease=Key.KEY_2, increment=1.0
            )
        )
        cfg = KeyboardControlCfg(
            action_mappings={"action": action_cfg},
            modifier_mappings={
                "slow": KeyboardControlCfg.ScaleModifierMappingCfg(key=Key.KEY_3, mode="toggle", scaling=0.2)
            },
        )
    else:
        action_cfg = (
            JoystickControlCfg.BinaryActionMappingCfg(button=Button.A)
            if mapping_kind == "binary"
            else JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A, button_negative=Button.B, mode="toggle", magnitude=1.0
            )
        )
        cfg = JoystickControlCfg(
            fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
            pause_button=Button.Y,
            action_mappings={"action": action_cfg},
            modifier_mappings={
                "slow": JoystickControlCfg.ScaleModifierMappingCfg(button=Button.X, mode="toggle", scaling=0.2)
            },
        )
    env = SimpleNamespace(
        action_manager=mock_manager_based_env_with_single_action.action_manager, app=object(), device="cpu"
    )
    manager = TeleoperationManager(SimpleNamespace(inputs=cfg), cast(ManagerBasedEnv, env))
    control = manager._devices["inputs"]

    def tap(key: Key, button: Button):
        if device == "keyboard":
            keyboard_dispatcher.keyboard(key.value, 0, 0, 0, True)
            keyboard_dispatcher.keyboard(key.value, 0, 0, 0, False)
        else:
            joystick = cast(JoystickMappingContext, control._context).joystick
            post_button_event(joystick, button, True)
            post_button_event(joystick, button, False)

    if device == "keyboard":
        tap(Key.KEY_A, Button.A)
    tap(Key.KEY_END, Button.Y)
    _, info = manager.compute()
    assert info["teleop_paused"]
    tap(Key.KEY_3, Button.X)
    tap(Key.KEY_1, Button.A)
    _, info = manager.compute()
    assert info["teleop_paused"]
    expected = (-1.0,) if mapping_kind == "binary" else (0.2,)
    assert info["teleop_action"] == pytest.approx(expected)
    tap(Key.KEY_END, Button.Y)
    _, info = manager.compute()
    assert not info["teleop_paused"]
    assert info["teleop_action"] == pytest.approx(expected)
    # Reset clears a queued pause press from the preceding episode.
    tap(Key.KEY_END, Button.Y)
    manager.reset()
    _, info = manager.compute()
    assert not info["teleop_paused"]
    tap(Key.KEY_END, Button.Y)
    _, info = manager.compute()
    assert info["teleop_paused"]


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("terminate", [False, True])
def test_paused_teleoperation_renders_without_advancing_episode(env_cfg, monkeypatch, terminate):
    from unittest.mock import Mock

    monkeypatch.setattr("agxcave.agxenvs.manager_based_env.time.sleep", lambda _: None)
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)
        obs, _ = env.reset()
        paused = True

        def compute_teleoperation():
            return (
                torch.zeros(env.action_manager.total_action_dim),
                {"teleop_paused": paused, "teleop_terminate_episode": terminate},
            )

        render = Mock()
        monkeypatch.setattr(env._sim_ctx, "render", render)
        before = (env.sim.getTimeStamp(), env.step_count, env._sim_step_count, env.total_step_count)
        with monkeypatch.context() as teleop_patch:
            teleop_patch.setattr(env.teleoperation_manager, "compute", compute_teleoperation)
            for _ in range(3):
                result_obs, reward, done, truncated, info = env.step(None)
                assert result_obs is obs
                assert reward == 0.0
                assert done == terminate
                assert not truncated
                assert info["teleop_paused"]
                extras = info["extras"]
                assert extras["terminated"] == terminate
                assert extras["truncated"] is False
                assert extras["episode_length"] == before[1]
                assert extras["sim_step_count"] == before[2]
                assert extras["total_step_count"] == before[3]
                # The teleoperation runner reads this when an episode ends.
                reasons = [k for k, v in extras.items() if k.startswith("Episode_Termination") and v == 1]
                assert reasons == (["Episode_Termination/teleoperation"] if terminate else [])
            assert render.call_count == 3
            assert (env.sim.getTimeStamp(), env.step_count, env._sim_step_count, env.total_step_count) == before
            paused = False
            env.step(None)
            assert env.sim.getTimeStamp() > before[0]
            assert env.step_count == before[1] + 1
        env.reset()
        _, _, done, truncated, info = env.step(torch.zeros(env.action_manager.total_action_dim))
        assert not done
        assert not truncated
        assert not info["extras"]["terminated"]
        assert info["extras"]["Episode_Termination/teleoperation"] == 0


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MISSING


@configclass
class ObservationsCfg(ConfigBase): ...


@configclass
class RewardsCfg(ConfigBase): ...


@configclass
class ActionsCfg(ConfigBase):
    arm_action: ActionTermCfg = MISSING
    gripper_action: BinaryJointPositionActionCfg = MISSING


@configclass
class MultiArmActionsCfg(ConfigBase):
    arm_1_action: ActionTermCfg = MISSING
    arm_2_action: ActionTermCfg = MISSING


@configclass
class OrderedKeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        # The mappings are intentionally defined in the same order as the corresponding actions.
        action_mappings={
            "panda_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
            ),
            "panda_joint2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
            ),
            "panda_joint3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
            ),
            "panda_joint4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
            ),
            "panda_joint5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
            ),
            "panda_joint6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
            ),
            "panda_joint7": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F5,
                key_decrease=Key.KEY_F6,
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
            ),
        }
    )


@configclass
class OrderedJoystickTeleoperationCfg(ConfigBase):
    joystick_control = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        # The mappings are intentionally defined in the same order as the corresponding actions.
        action_mappings={
            "panda_joint1": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.LS_X,
            ),
            "panda_joint2": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.LS_Y,
            ),
            "panda_joint3": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.RS_X,
            ),
            "panda_joint4": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.RS_Y,
            ),
            "panda_joint5": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
            ),
            "panda_joint6": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.X,
                button_negative=Button.Y,
            ),
            "panda_joint7": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.LB,
                button_negative=Button.RB,
            ),
            "panda_finger_joint1": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.LS,
                button_negative=Button.RS,
            ),
        },
    )


@configclass
class UnorderedKeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        # The mappings are intentionally defined scrambled to ensure they are
        # automatically reordered.
        action_mappings={
            "panda_joint2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
            ),
            "panda_joint4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
            ),
            "non_existing_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_9,
                key_decrease=Key.KEY_0,
            ),
            "panda_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
            ),
            "panda_joint5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
            ),
            "panda_joint7": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F5,
                key_decrease=Key.KEY_F6,
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
            ),
            "panda_joint3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
            ),
            "panda_joint6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
            ),
        }
    )


@configclass
class UnorderedJoystickTeleoperationCfg(ConfigBase):
    joystick_control = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        # The mappings are intentionally defined scrambled to ensure they are
        # automatically reordered.
        action_mappings={
            "panda_joint2": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.LS_Y,
            ),
            "panda_joint4": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.RS_Y,
            ),
            "non_existing_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.BACK,
                button_negative=Button.START,
            ),
            "panda_joint1": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.LS_X,
            ),
            "panda_joint5": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
            ),
            "panda_joint7": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.LB,
                button_negative=Button.RB,
            ),
            "panda_finger_joint1": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.LS,
                button_negative=Button.RS,
            ),
            "panda_joint3": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.RS_X,
            ),
            "panda_joint6": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.X,
                button_negative=Button.Y,
            ),
        },
    )


@configclass
class ArmFirstKeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_action": KeyboardControlCfg.PositionActionMappingCfg(
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_1,
                    key_decrease=Key.KEY_2,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_3,
                    key_decrease=Key.KEY_4,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_5,
                    key_decrease=Key.KEY_6,
                ),
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
            ),
        }
    )


@configclass
class ArmLastKeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
            ),
            "arm_action": KeyboardControlCfg.PositionActionMappingCfg(
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_1,
                    key_decrease=Key.KEY_2,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_3,
                    key_decrease=Key.KEY_4,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_5,
                    key_decrease=Key.KEY_6,
                ),
            ),
        }
    )


@configclass
class MultiArmKeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_1_action": KeyboardControlCfg.PositionActionMappingCfg(
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_1,
                    key_decrease=Key.KEY_2,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_3,
                    key_decrease=Key.KEY_4,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_5,
                    key_decrease=Key.KEY_6,
                ),
            ),
            "arm_2_action": KeyboardControlCfg.PositionActionMappingCfg(
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F1,
                    key_decrease=Key.KEY_F2,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F3,
                    key_decrease=Key.KEY_F4,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F5,
                    key_decrease=Key.KEY_F6,
                ),
            ),
        }
    )


class MockKeyboardEvent(KeyboardCallback.Data):
    def __init__(self, down: bool) -> None:
        super().__init__(
            name="test_keyboard_event",
            key=ord("a"),
            modKey=0,
            callback=lambda event: None,
            mode=KeyboardCallback.Mode.NATIVE,
        )
        self.down = down
        self.isKeyDown = down


@pytest.fixture()
def mock_manager_based_env_without_actions():
    class MockActionManager:
        @property
        def active_terms(self):
            return []

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_single_action():

    @dataclass
    class MockAction:
        action_names = ("action",)

    @dataclass
    class MockActionManager:
        _action = MockAction()

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, _):
            return self._action

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_three_actions():

    @dataclass
    class MockAction:
        action_names = ("action_1", "action_2", "action_3")

    @dataclass
    class MockActionManager:
        _actions = (MockAction(), MockAction(), MockAction())

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, name: str):
            index = self._actions.index(name)
            return self._actions[index]

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_relative_task_space_action():
    @dataclass
    class MockActionCfg:
        use_relative_targets = True
        command_type = "position"

    @dataclass
    class MockAction:
        action_names = None
        cfg = MockActionCfg()

    @dataclass
    class MockActionManager:
        _action = MockAction()

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, _):
            return self._action

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_absolute_task_space_action():
    @dataclass
    class MockActionCfg:
        use_relative_targets = False
        scale = 0.5
        command_type = "position"

    class MockChain:
        def compute_FK_b(self, q) -> agx_math.AgxPose:
            return agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.11, 0.0)), agx.Vec3(1.2, 3.4, 5.6)

    @dataclass
    class MockAction:
        action_names = None
        cfg = MockActionCfg()

        _chain = MockChain()

        def _get_current_q(self) -> list[float]:
            return [0.0]

    @dataclass
    class MockActionManager:
        _action = MockAction()

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, _):
            return self._action

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture(autouse=True, params=(True, False))
def mock_controller(monkeypatch, request):
    # Backend-independent tests override this parameter; joystick tests retain both.
    # See _plan/pytest-runtime-test-cleanup.md for the coverage audit.
    # These mocked gamepad tests do not exercise audio. Avoid retrying unavailable
    # host audio hardware on every pygame.init() call.
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    button_states: dict[int, bool] = {}
    post_event = pygame.event.post

    def post_with_button_state(event):
        down = pygame.CONTROLLERBUTTONDOWN if request.param else pygame.JOYBUTTONDOWN
        up = pygame.CONTROLLERBUTTONUP if request.param else pygame.JOYBUTTONUP
        if event.type in (down, up) and event.instance_id == 7:
            button_states[event.button] = event.type == down
        return post_event(event)

    monkeypatch.setattr(pygame.event, "post", post_with_button_state)

    class MockController:
        def get_axis(self, _) -> float:
            return 0.0

        def get_hat(self, _) -> tuple[float, float]:
            return 0.0, 0.0

        def get_button(self, index) -> bool:
            return button_states.get(index, False)

    class MockJoystick:
        def get_instance_id(self) -> int:
            return 7

        def get_axis(self, _) -> float:
            return 0.0

        def get_hat(self, _) -> tuple[float, float]:
            return 0.0, 0.0

        def get_button(self, index) -> bool:
            return button_states.get(index, False)

    # Mock that one joystick is connected.
    monkeypatch.setattr(pygame.joystick, "get_count", lambda: 1)
    monkeypatch.setattr(pygame.joystick, "Joystick", lambda _: MockJoystick())
    monkeypatch.setattr(controller, "get_count", lambda: 1)
    monkeypatch.setattr(controller, "is_controller", lambda _: request.param)
    monkeypatch.setattr(controller, "Controller", lambda _: MockController())

    return request.param


@pytest.fixture(autouse=True)
def mock_keyboard(monkeypatch):
    monkeypatch.setattr(KeyboardCallback, "bind", lambda name, key, callback, mode=None: None)


def create_mapping_context_with_fallback() -> JoystickMappingContext:
    return JoystickMappingContext(joystick=Joystick(JoystickControlCfg.FallbackInputMapCfg()))


@pytest.fixture()
def keyboard_dispatcher(monkeypatch):
    dispatcher = KeyboardCallback()

    def bind(name, key, callback, mode=KeyboardCallback.Mode.EXTENDED):
        dispatcher.bindings[name] = KeyboardCallback.Data(name, key, 0, callback, mode)
        dispatcher.key_name_bindings[key] = name

    monkeypatch.setattr(KeyboardCallback, "bind", bind)
    return dispatcher


def post_button_event(joystick: Joystick, button: Button, down: bool, instance_id: int = 7) -> None:
    if joystick._is_controller:
        kind = pygame.CONTROLLERBUTTONDOWN if down else pygame.CONTROLLERBUTTONUP
    else:
        kind = pygame.JOYBUTTONDOWN if down else pygame.JOYBUTTONUP
    pygame.event.post(pygame.event.Event(kind, button=joystick._get_button_index(button), instance_id=instance_id))


@pytest.mark.parametrize("mode", ["hold", "toggle"])
def test_scalar_button_values_change_only_on_update(mode):
    context = create_mapping_context_with_fallback()
    cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=Button.A, button_negative=Button.B, mode=mode, magnitude=1.0
    )
    mapping = cfg.class_type(cfg, "action", context)

    def dispatch():
        for event in pygame.event.get():
            context.joystick.handle_button_event(event)

    post_button_event(context.joystick, Button.A, True)
    dispatch()
    assert mapping.values == (0.0,)
    mapping.update()
    assert mapping.values == (1.0,)
    assert mapping.values == (1.0,)

    post_button_event(context.joystick, Button.A, False)
    post_button_event(context.joystick, Button.B, True)
    dispatch()
    assert mapping.values == (1.0,)
    mapping.update()
    assert mapping.values == (-1.0,)
    assert mapping.values == (-1.0,)


@pytest.mark.parametrize("kind", ["position", "pose"])
@pytest.mark.parametrize("mode", ["hold", "toggle"])
def test_composite_mapping_updates_button_inputs(mock_manager_based_env_with_relative_task_space_action, kind, mode):
    position = {
        "x": JoystickControlCfg.ScalarActionButtonMappingCfg(
            button_positive=Button.A, button_negative=Button.B, mode=mode, magnitude=2.0
        ),
        "y": JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_X),
        "z": JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_Y),
    }
    if kind == "pose":
        mapping_cfg = JoystickControlCfg.PoseActionMappingCfg(
            **position,
            rot_x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.RS_X),
            rot_y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.RS_Y),
            rot_z=JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.X, button_negative=Button.Y, mode=mode, magnitude=3.0
            ),
        )
        buttons = (Button.A, Button.X)
        expected = (2.0, 0.0, 0.0, 0.0, 0.0, 3.0)
    else:
        mapping_cfg = JoystickControlCfg.PositionActionMappingCfg(**position)
        buttons = (Button.A,)
        expected = (2.0, 0.0, 0.0)
    cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(), action_mappings={"action_term": mapping_cfg}
    )
    control = cfg.class_type(mock_manager_based_env_with_relative_task_space_action, cfg)
    for button in buttons:
        post_button_event(control._context.joystick, button, True)
        if mode == "toggle":
            post_button_event(control._context.joystick, button, False)
    assert control.get_action() == pytest.approx(expected)
    assert control.get_action() == pytest.approx(expected)
    if mode == "hold":
        for button in buttons:
            post_button_event(control._context.joystick, button, False)
        assert control.get_action() == pytest.approx((0.0,) * len(expected))


def test_cylindrical_mapping_updates_button_inputs(panda_action_env):
    action_cfg = BoomTipVelocityActionCfg(asset_name="robot", chain_name="arm", slew_joint_name="panda_joint3")
    action = BoomTipVelocityAction(action_cfg, panda_action_env)
    cfg = JoystickControlCfg.CylindricalActionMappingCfg(
        r=JoystickControlCfg.ScalarActionButtonMappingCfg(
            button_positive=Button.A, button_negative=Button.B, mode="toggle"
        ),
        theta=JoystickControlCfg.ScalarActionButtonMappingCfg(
            button_positive=Button.X, button_negative=Button.Y, mode="toggle"
        ),
        z=JoystickControlCfg.ScalarActionButtonMappingCfg(
            button_positive=Button.LB, button_negative=Button.RB, mode="toggle"
        ),
    )
    context = create_mapping_context_with_fallback()
    mapping = cfg.class_type(cfg, "tip", context, action)
    for button in (Button.A, Button.X, Button.LB):
        post_button_event(context.joystick, button, True)
        post_button_event(context.joystick, button, False)
    for event in pygame.event.get():
        context.joystick.handle_button_event(event)
    assert mapping.values == (0.0, 0.0, 0.0)
    mapping.update()
    assert mapping.values == (1.0, 1.0, 1.0)
    mapping.update()
    assert mapping.values == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("hold", [False, True])
def test_keyboard_scalar_quick_taps_and_repeats(keyboard_dispatcher, hold):
    cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_1, key_decrease=Key.KEY_2, increment=1.0, min_value=None, max_value=None, hold=hold
    )
    mapping = cfg.class_type(cfg, "action", KeyboardMappingContext())
    keyboard_dispatcher.keyboard(Key.KEY_1.value, 0, 0, 0, True)
    keyboard_dispatcher.keyboard(Key.KEY_1.value, 0, 0, 0, False)
    assert mapping.values == ((0.0,) if hold else (1.0,))
    keyboard_dispatcher.keyboard(Key.KEY_1.value, 0, 0, 0, True)
    keyboard_dispatcher.keyboard(Key.KEY_1.value, 0, 0, 0, True)
    assert mapping.values == ((1.0,) if hold else (2.0,))
    # Each key has its own press edge, even while the other remains held.
    keyboard_dispatcher.keyboard(Key.KEY_2.value, 0, 0, 0, True)
    assert mapping.values == ((0.0,) if hold else (1.0,))
    if not hold:
        mapping.reset()
        keyboard_dispatcher.keyboard(Key.KEY_2.value, 0, 0, 0, True)
        assert mapping.values == (0.0,)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("mode", ["hold", "toggle"])
def test_keyboard_modifier_captures_quick_taps(keyboard_dispatcher, mode):
    cfg = KeyboardControlCfg.ScaleModifierMappingCfg(key=Key.KEY_0, mode=mode, scaling=0.2)
    context = KeyboardMappingContext()
    mapping = cfg.class_type(cfg, "slow", context)
    keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, True)
    keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, False)
    assert context.scaling == pytest.approx(0.2 if mode == "toggle" else 1.0)
    keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, True)
    keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, True)
    assert context.scaling == pytest.approx(1.0 if mode == "toggle" else 0.2)
    if mode == "toggle":
        context.reset()
        mapping.reset()
        keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, True)
        assert context.scaling == 1.0
        keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, False)
        keyboard_dispatcher.keyboard(Key.KEY_0.value, 0, 0, 0, True)
        assert context.scaling == pytest.approx(0.2)


def test_joystick_scalar_toggle_captures_quick_taps(mock_manager_based_env_with_single_action):
    cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A, button_negative=Button.B, mode="toggle", magnitude=1.0
            )
        },
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    joystick = control._context.joystick
    post_button_event(joystick, Button.A, True)
    post_button_event(joystick, Button.A, False)
    assert control.get_action() == (1.0,)
    assert control.get_action() == (1.0,)
    # Preserve the order of separate positive and negative taps in one update.
    control.reset()
    for button in (Button.B, Button.A):
        post_button_event(joystick, button, True)
        post_button_event(joystick, button, False)
    assert control.get_action() == (1.0,)
    post_button_event(joystick, Button.A, True)
    assert control.get_action() == (0.0,)
    control.reset()
    assert control.get_action() == (0.0,)


@pytest.mark.parametrize("mode", ["hold", "toggle"])
def test_joystick_modifier_captures_quick_taps(mock_manager_based_env_with_single_action, monkeypatch, mode):
    cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={"action": JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_X)},
        modifier_mappings={"slow": JoystickControlCfg.ScaleModifierMappingCfg(button=Button.A, mode=mode, scaling=0.2)},
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    joystick = control._context.joystick
    monkeypatch.setattr(joystick, "read_thumbstick", lambda _: 1.0)
    post_button_event(joystick, Button.A, True)
    post_button_event(joystick, Button.A, False)
    assert control.get_action() == pytest.approx((0.2 if mode == "toggle" else 1.0,))
    assert control.get_action() == pytest.approx((0.2 if mode == "toggle" else 1.0,))
    control.reset()
    assert control.get_action() == (1.0,)
    if mode == "toggle":
        post_button_event(joystick, Button.A, True)
        assert control.get_action() == pytest.approx((0.2,))
        control.reset()
        # A held input after reset must wait for another physical press.
        assert control.get_action() == (1.0,)
        post_button_event(joystick, Button.A, True, instance_id=8)
        assert control.get_action() == (1.0,)
        post_button_event(joystick, Button.A, False)
        post_button_event(joystick, Button.A, True)
        assert control.get_action() == pytest.approx((0.2,))
        for _ in range(3):
            post_button_event(joystick, Button.A, False)
            post_button_event(joystick, Button.A, True)
        assert control.get_action() == (1.0,)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_keyboard_binary_toggle_captures_quick_taps(keyboard_dispatcher):
    cfg = KeyboardControlCfg.BinaryActionMappingCfg(key=Key.KEY_O)
    mapping = cfg.class_type(cfg, "gripper", KeyboardMappingContext())
    keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
    keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, False)
    assert mapping.values == (-1.0,)


@pytest.mark.parametrize("mapping_kind", ["binary", "scalar", "modifier"])
@pytest.mark.parametrize("released_before_reset", [False, True])
def test_joystick_reset_discards_queued_presses(
    mock_manager_based_env_with_single_action, monkeypatch, mapping_kind, released_before_reset
):
    cfg = JoystickControlCfg(fallback_input_map=JoystickControlCfg.FallbackInputMapCfg())
    if mapping_kind == "binary":
        cfg.action_mappings = {"action": JoystickControlCfg.BinaryActionMappingCfg(button=Button.A)}
        initial, toggled = 1.0, -1.0
    elif mapping_kind == "scalar":
        cfg.action_mappings = {
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A, button_negative=Button.B, mode="toggle"
            )
        }
        initial, toggled = 0.0, 1.0
    else:
        cfg.action_mappings = {"action": JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_X)}
        cfg.modifier_mappings = {
            "slow": JoystickControlCfg.ScaleModifierMappingCfg(button=Button.A, mode="toggle", scaling=0.2)
        }
        initial, toggled = 1.0, 0.2
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    joystick = control._context.joystick
    monkeypatch.setattr(joystick, "read_thumbstick", lambda _: 1.0)
    post_button_event(joystick, Button.A, True)
    if released_before_reset:
        post_button_event(joystick, Button.A, False)

    # Reset before get_action has consumed the press from the previous episode.
    control.reset()
    assert control.get_action() == pytest.approx((initial,))
    assert control.get_action() == pytest.approx((initial,))
    if not released_before_reset:
        post_button_event(joystick, Button.A, False)
        assert control.get_action() == pytest.approx((initial,))
    post_button_event(joystick, Button.A, True)
    assert control.get_action() == pytest.approx((toggled,))


def test_joystick_reset_preserves_unrelated_events(mock_manager_based_env_with_single_action):
    cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={"action": JoystickControlCfg.BinaryActionMappingCfg(button=Button.A)},
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    joystick = control._context.joystick
    down_event = pygame.CONTROLLERBUTTONDOWN if joystick._is_controller else pygame.JOYBUTTONDOWN
    other_stream = pygame.JOYBUTTONDOWN if joystick._is_controller else pygame.CONTROLLERBUTTONDOWN
    retained = [
        pygame.event.Event(pygame.QUIT),
        pygame.event.Event(down_event, button=joystick._get_button_index(Button.B), instance_id=7),
        pygame.event.Event(down_event, button=joystick._get_button_index(Button.A), instance_id=8),
        pygame.event.Event(other_stream, button=joystick._get_button_index(Button.A), instance_id=7),
        pygame.event.Event(down_event, button=joystick._terminate_episode_button_index, instance_id=7),
    ]
    pygame.event.clear()
    for event in retained:
        pygame.event.post(event)
        post_button_event(joystick, Button.A, True)
    control.reset()
    assert pygame.event.get() == retained


def test_joystick_binary_toggle_captures_quick_taps(mock_manager_based_env_with_single_action):
    cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(button_a=40),
        action_mappings={"action": JoystickControlCfg.BinaryActionMappingCfg(button=Button.A)},
    )
    control = cfg.class_type(mock_manager_based_env_with_single_action, cfg)
    joystick = control._context.joystick
    post_button_event(joystick, Button.A, True)
    post_button_event(joystick, Button.A, False)
    assert control.get_action() == (-1.0,)
    # Ignore other devices, unmapped buttons, and the duplicate SDL backend stream.
    post_button_event(joystick, Button.A, True, instance_id=8)
    post_button_event(joystick, Button.B, True)
    other_stream = pygame.JOYBUTTONDOWN if joystick._is_controller else pygame.CONTROLLERBUTTONDOWN
    pygame.event.post(pygame.event.Event(other_stream, button=joystick._get_button_index(Button.A), instance_id=7))
    assert control.get_action() == (-1.0,)
    # Preserve every distinct tap, even when several arrive in one update.
    for _ in range(3):
        post_button_event(joystick, Button.A, True)
        post_button_event(joystick, Button.A, False)
    assert control.get_action() == (1.0,)


@pytest.fixture()
def env_cfg() -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=SceneCfg(robot=FRANKA_PANDA_CFG),
        observations=ObservationsCfg(),
        rewards=RewardsCfg(),
        actions=ActionsCfg(
            arm_action=JointPositionActionCfg(
                asset_name="robot",
                joint_names=FRANKA_ARM_JOINTS,
                scale=0.5,
                offset=FRANKA_ARM_DEFAULTS,
                action_bounds=(-100, 100),
            ),
            gripper_action=BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=("panda_finger_joint1",),
                open_command={"panda_finger_joint1": 0.04},
                close_command={"panda_finger_joint1": 0.0},
            ),
        ),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda env: torch.tensor(False))),
    )


@pytest.fixture()
def task_space_env_cfg() -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=SceneCfg(robot=FRANKA_PANDA_CFG),
        observations=ObservationsCfg(),
        rewards=RewardsCfg(),
        actions=ActionsCfg(
            arm_action=TaskSpacePositionActionCfg(
                asset_name="robot",
                chain_name="arm",
            ),
            gripper_action=BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=("panda_finger_joint1",),
                open_command={"panda_finger_joint1": 0.04},
                close_command={"panda_finger_joint1": 0.0},
            ),
        ),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda env: torch.tensor(False))),
    )


@pytest.fixture()
def multi_arm_env_cfg() -> ManagerBasedEnvCfg:
    robot = FRANKA_PANDA_CFG
    # Add a kinematic chain for the second task-space mapping.
    robot.kinematic_chains["arm_2"] = KinematicChainCfg(
        base_body="panda_link0",
        end_body="panda_hand",
        ee_frame_name="panda_hand.ee_frame",
    )

    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=SceneCfg(robot=robot),
        observations=ObservationsCfg(),
        rewards=RewardsCfg(),
        actions=MultiArmActionsCfg(
            arm_1_action=TaskSpacePoseActionCfg(
                asset_name="robot",
                chain_name="arm",
            ),
            arm_2_action=TaskSpacePoseActionCfg(
                asset_name="robot",
                chain_name="arm_2",
            ),
        ),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda env: torch.tensor(False))),
    )


def test_cannot_create_joystick_mapping_without_joystick_connected(monkeypatch):
    """Ensures joystick mappings require a joystick to be connected."""

    # Moch that no joystick is connected.
    monkeypatch.setattr(controller, "get_count", lambda: 0)

    mappping_cfg = JoystickScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_X)
    with pytest.raises(RuntimeError, match="Please connect a joystick/gamepad"):
        mappping_cfg.class_type(mappping_cfg, "placeholder_name", create_mapping_context_with_fallback())


def test_can_create_joystick_mapping_with_joystick_connected():
    """Ensures a joystick mapping can be created if a joystick is connected."""

    mappping_cfg = JoystickScalarActionThumbstickMappingCfg(axis=ThumbstickAxis.LS_X)
    mappping_cfg.class_type(mappping_cfg, "placeholder_name", create_mapping_context_with_fallback())


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_cannot_create_control_base_class(env_cfg):
    """Ensures base control class cannot be created."""

    control_cfg = TeleoperationControlCfg()
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)
        with pytest.raises(TypeError, match="abstract"):
            control_cfg.class_type(env, control_cfg)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_cannot_create_keyboard_control_with_missing_mappings(env_cfg):
    """Ensures keyboard control with missing mappings cannot be created."""

    control_cfg = KeyboardControlCfg()
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)

        with pytest.raises(RuntimeError, match="No teleoperation mapping specified"):
            control_cfg.class_type(env, control_cfg)


def test_cannot_create_joystick_control_with_missing_mappings(env_cfg):
    """Ensures joystick control with missing mappings cannot be created."""

    control_cfg = JoystickControlCfg(fallback_input_map=JoystickControlCfg.FallbackInputMapCfg())
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)

        with pytest.raises(RuntimeError, match="No teleoperation mapping specified"):
            control_cfg.class_type(env, control_cfg)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_can_create_keyboard_control_with_correct_mappings(env_cfg):
    """Ensures keyboard control with correct mappings can be created."""

    # Create env without teleoperation so that we can create the teleoperation ourselves within the cleanup scope.
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)

        teleoperation_cfg = OrderedKeyboardTeleoperationCfg()
        control_cfg = teleoperation_cfg.keyboard_control
        assert isinstance(control_cfg, KeyboardControlCfg)

        control_cfg.class_type(env, control_cfg)


def test_can_create_joystick_control_with_correct_mappings(env_cfg):
    """Ensures joystick control with correct mappings can be created."""

    # Create env without teleoperation so that we can create the teleoperation ourselves within the cleanup scope.
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)

        teleoperation_cfg = OrderedJoystickTeleoperationCfg()
        control_cfg = teleoperation_cfg.joystick_control
        assert isinstance(control_cfg, JoystickControlCfg)

        control_cfg.class_type(env, control_cfg)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_scalar_gripper_mapping_keeps_zero_input(env_cfg):
    """Selecting a binary controller must not change a scalar mapping's output."""
    env = ManagerBasedEnv(cfg=env_cfg)
    try:
        control_cfg = OrderedKeyboardTeleoperationCfg().keyboard_control
        control = control_cfg.class_type(env, control_cfg)
        assert control.get_action()[-1] == 0.0
    finally:
        env.close()


def test_keyboard_binary_mapping_reserves_keys():
    cfg = KeyboardControlCfg.BinaryActionMappingCfg(key=Key.KEY_O)
    context = KeyboardMappingContext()
    cfg.class_type(cfg, "first", context)
    with pytest.raises(ValueError, match="key is already mapped"):
        cfg.class_type(cfg, "binary", context)


def test_joystick_binary_mapping_reserves_buttons():
    cfg = JoystickControlCfg.BinaryActionMappingCfg(button=Button.A)
    context = create_mapping_context_with_fallback()
    cfg.class_type(cfg, "first", context)
    with pytest.raises(ValueError, match="button is already mapped"):
        cfg.class_type(cfg, "binary", context)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("scaling", [1.0, 0.2])
def test_keyboard_binary_gripper_commands_are_normalized_before_recording(env_cfg, scaling, keyboard_dispatcher):
    env = ManagerBasedEnv(cfg=env_cfg)
    try:
        control_cfg = OrderedKeyboardTeleoperationCfg().keyboard_control
        control_cfg.action_mappings["panda_finger_joint1"] = KeyboardControlCfg.BinaryActionMappingCfg(
            key=Key.KEY_O,
        )
        control = control_cfg.class_type(env, control_cfg)
        control._context.scale_factors.append(scaling)
        mappings = dict(control._action_mappings)
        arm = mappings["panda_joint1"]
        gripper = mappings["panda_finger_joint1"]
        assert isinstance(arm, KeyboardScalarActionMapping)
        assert isinstance(gripper, KeyboardBinaryActionMapping)
        down = cast(KeyboardCallback.Data, MockKeyboardEvent(down=True))
        arm._key_callback(down, should_increase=True)

        # Initial command is open; continuous arm values retain their scale.
        command = control.get_action()
        assert command[0] == pytest.approx(arm.cfg.increment * scaling)
        assert command[-1] == 1.0

        for expected, target in [(-1.0, 0.0), (1.0, 0.04), (-1.0, 0.0)]:
            keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
            keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
            keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, False)
            command = control.get_action()
            assert command[-1] == expected
            env.action_manager.process_action(torch.from_numpy(command))
            # The collector records this vector, rather than physical joint targets.
            assert env.action_manager.action[-1].item() == expected
            term = cast(BinaryJointAction, env.action_manager.get_term("gripper_action"))
            assert term.processed_actions.tolist() == pytest.approx([target])

        assert control.get_action()[-1] == -1.0
        control.reset()
        assert control.get_action()[-1] == 1.0
    finally:
        env.close()


@pytest.mark.parametrize("scaling", [1.0, 0.2])
def test_joystick_binary_gripper_commands_are_normalized_before_recording(env_cfg, scaling, monkeypatch):
    env = ManagerBasedEnv(cfg=env_cfg)
    try:
        control_cfg = OrderedJoystickTeleoperationCfg().joystick_control
        control_cfg.action_mappings["panda_finger_joint1"] = JoystickControlCfg.BinaryActionMappingCfg(
            button=Button.RS,
        )
        control = control_cfg.class_type(env, control_cfg)
        control._context.scale_factors.append(scaling)
        joystick = control._context.joystick
        monkeypatch.setattr(joystick, "read_thumbstick", lambda _: 0.5)
        monkeypatch.setattr(joystick, "read_button", lambda _: False)
        command = control.get_action()
        assert command[0] == pytest.approx(0.5 * scaling)
        assert command[-1] == 1.0

        for expected, target in [(-1.0, 0.0), (1.0, 0.04), (-1.0, 0.0)]:
            post_button_event(joystick, Button.RS, True)
            assert control.get_action()[-1] == expected
            assert control.get_action()[-1] == expected
            post_button_event(joystick, Button.RS, False)
            command = control.get_action()
            assert command[-1] == expected  # Retained after release, including slow mode.
            env.action_manager.process_action(torch.from_numpy(command))
            assert env.action_manager.action[-1].item() == expected
            term = cast(BinaryJointAction, env.action_manager.get_term("gripper_action"))
            assert term.processed_actions.tolist() == pytest.approx([target])

        control.reset()
        assert control.get_action()[-1] == 1.0
    finally:
        env.close()


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_keyboard_mappings_ordered_by_action(env_cfg):
    """Ensures the teleoperation mappings are ordered by action.

    Teleoperation works by overriding the action vector. It is therefore
    important that each teleoperation mapping is mapped to the correct action.
    This mapping should be correct independent of the order that the mappings
    are defined in the teleoperation config.

    This test validates the mappings by defining them in a scrambled order.
    Also, the config includes an extra mapping without a corresponding action
    which should be filtered out.
    """

    env_cfg.teleoperation = UnorderedKeyboardTeleoperationCfg()
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)

        # Actions define the correct joint order.
        joint_names_from_actions: list[str] = []
        for action in fields(env_cfg.actions):
            action_cfg = getattr(env_cfg.actions, action.name)
            assert isinstance(action_cfg, JointActionCfg) or isinstance(action_cfg, BinaryJointActionCfg)
            assert action_cfg.joint_names is not None
            joint_names_from_actions.extend(action_cfg.joint_names)

        # Original keyboard config have mappings not defined in the same order as the actions.
        teleoperation_cfg = env_cfg.teleoperation
        assert isinstance(teleoperation_cfg, UnorderedKeyboardTeleoperationCfg)
        unsorted_control_cfg = teleoperation_cfg.keyboard_control
        joint_names_from_unsorted_mappings = list(unsorted_control_cfg.action_mappings.keys())

        # Ensure the config includes one mapping too many.
        assert len(joint_names_from_unsorted_mappings) == len(joint_names_from_actions) + 1

        # Ensure original keyboard mapping is defined in an incorrect order.
        assert not all(
            correct_name == unsorted_name
            for correct_name, unsorted_name in zip(joint_names_from_actions, joint_names_from_unsorted_mappings)
        )

        # The teleoperation and control configs should also be available via the env.
        env_teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(env_teleoperation_cfg, UnorderedKeyboardTeleoperationCfg)
        env_control_cfg = env_teleoperation_cfg.keyboard_control
        assert isinstance(env_control_cfg, KeyboardControlCfg)

        # An instantiated keyboard control should have mappings sorted by action.
        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["keyboard_control"]
        joint_names_from_sorted_mappings = [name for name, _ in control._action_mappings]

        # Ensure the extra mapping was filtered out.
        assert len(joint_names_from_sorted_mappings) == len(joint_names_from_actions)

        # Ensure updated keyboard mapping is sorted correctly.
        assert all(
            correct_name == sorted_name
            for correct_name, sorted_name in zip(joint_names_from_actions, joint_names_from_sorted_mappings)
        )


def test_joystick_mappings_ordered_by_action(env_cfg):
    """Same as `test_keyboard_mappings_ordered_by_action` but for joystick."""

    env_cfg.teleoperation = UnorderedJoystickTeleoperationCfg()
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=env_cfg)
        cleanup.callback(env.close)

        # Actions define the correct joint order.
        joint_names_from_actions: list[str] = []
        for action in fields(env_cfg.actions):
            action_cfg = getattr(env_cfg.actions, action.name)
            assert isinstance(action_cfg, JointActionCfg) or isinstance(action_cfg, BinaryJointActionCfg)
            assert action_cfg.joint_names is not None
            joint_names_from_actions.extend(action_cfg.joint_names)

        # Original joystick config have mappings not defined in the same order as the actions.
        teleoperation_cfg = env_cfg.teleoperation
        assert isinstance(teleoperation_cfg, UnorderedJoystickTeleoperationCfg)
        unsorted_control_cfg = teleoperation_cfg.joystick_control
        joint_names_from_unsorted_mappings = list(unsorted_control_cfg.action_mappings.keys())

        # Ensure the config includes one mapping too many.
        assert len(joint_names_from_unsorted_mappings) == len(joint_names_from_actions) + 1

        # Ensure original joystick mapping is defined in an incorrect order.
        assert not all(
            correct_name == unsorted_name
            for correct_name, unsorted_name in zip(joint_names_from_actions, joint_names_from_unsorted_mappings)
        )

        # The teleoperation and control configs should also be available via the env.
        env_teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(env_teleoperation_cfg, UnorderedJoystickTeleoperationCfg)
        env_control_cfg = env_teleoperation_cfg.joystick_control
        assert isinstance(env_control_cfg, JoystickControlCfg)

        # An instantiated keyboard control should have mappings sorted by action.
        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["joystick_control"]
        joint_names_from_sorted_mappings = [name for name, _ in control._action_mappings]

        # Ensure the extra mapping was filtered out.
        assert len(joint_names_from_sorted_mappings) == len(joint_names_from_actions)

        # Ensure updated joystick mapping is sorted correctly.
        assert all(
            correct_name == sorted_name
            for correct_name, sorted_name in zip(joint_names_from_actions, joint_names_from_sorted_mappings)
        )


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_multiple_task_space_mappings_map_to_different_actions(multi_arm_env_cfg):
    """Ensures multiple task-space mappings map to different actions.

    This ensures a task-space mapping is bound to an action by name, not type.
    """

    multi_arm_env_cfg.teleoperation = MultiArmKeyboardTeleoperationCfg()
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=multi_arm_env_cfg)
        cleanup.callback(env.close)

        teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(teleoperation_cfg, MultiArmKeyboardTeleoperationCfg)
        control_cfg = teleoperation_cfg.keyboard_control
        assert isinstance(control_cfg, KeyboardControlCfg)

        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["keyboard_control"]

        _, mapping_1 = control._action_mappings[0]
        _, mapping_2 = control._action_mappings[1]
        assert mapping_1 != mapping_2


@pytest.mark.parametrize("TeleoperationCfg", [ArmFirstKeyboardTeleoperationCfg, ArmLastKeyboardTeleoperationCfg])
@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_mix_of_mapping_types_ordered_by_action(task_space_env_cfg, TeleoperationCfg):
    """Ensures different mapping types are ordered by action."""

    task_space_env_cfg.teleoperation = TeleoperationCfg()
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=task_space_env_cfg)
        cleanup.callback(env.close)

        teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(teleoperation_cfg, ArmFirstKeyboardTeleoperationCfg | ArmLastKeyboardTeleoperationCfg)
        control_cfg = teleoperation_cfg.keyboard_control
        assert isinstance(control_cfg, KeyboardControlCfg)
        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["keyboard_control"]

        _, mapping_1 = control._action_mappings[0]
        _, mapping_2 = control._action_mappings[1]
        assert isinstance(mapping_1, PositionActionMapping)
        assert isinstance(mapping_2, ScalarActionMapping)


@pytest.mark.parametrize("reserved_key", RESERVED_KEYS)
@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_cannot_map_reserved_keys(reserved_key):
    """Ensures reserved keys cannot be mapped."""

    # Scalar mapping.
    scalar_mapping_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=reserved_key,
        key_decrease=Key.KEY_O,
    )
    with pytest.raises(ValueError, match="key is reserved"):
        scalar_mapping_cfg.class_type(scalar_mapping_cfg, "", KeyboardMappingContext())

    # Modifier mapping.
    modifier_mapping_cfg = KeyboardControlCfg.ScaleModifierMappingCfg(
        key=reserved_key,
    )
    with pytest.raises(ValueError, match="key is reserved"):
        modifier_mapping_cfg.class_type(modifier_mapping_cfg, "", KeyboardMappingContext())


@pytest.mark.parametrize("reserved_button", RESERVED_BUTTONS)
def test_cannot_map_reserved_buttons(reserved_button):
    """Ensures reserved buttons cannot be mapped."""

    # Scalar mapping.
    scalar_mapping = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=reserved_button,
        button_negative=Button.A,
    )
    with pytest.raises(ValueError, match="button is reserved"):
        scalar_mapping.class_type(scalar_mapping, "", create_mapping_context_with_fallback())

    # Modifier mapping.
    modifier_mapping = JoystickControlCfg.ScaleModifierMappingCfg(
        button=reserved_button,
    )
    with pytest.raises(ValueError, match="button is reserved"):
        modifier_mapping.class_type(modifier_mapping, "", create_mapping_context_with_fallback())


@pytest.mark.parametrize(
    "reserved_button",
    (Button.VIEW, Button.SHARE, Button.CREATE, Button.MENU, Button.OPTIONS),
)
def test_cannot_map_reserved_button_synonyms_with_controller(reserved_button):
    """Ensures every controller synonym of a reserved button is reserved."""

    context = create_mapping_context_with_fallback()
    context.joystick._is_controller = True

    with pytest.raises(ValueError, match="button is reserved"):
        context.joystick.reserve_button(reserved_button, context.naming_convention)


@pytest.mark.parametrize("mock_controller", [False], indirect=True)
def test_fallback_input_map_is_used_for_mapping_reservations(monkeypatch):
    """Ensures the fallback map determines the reserved inputs."""

    monkeypatch.setattr(controller, "is_controller", lambda _: False)
    fallback_input_map = JoystickControlCfg.FallbackInputMapCfg(button_start=42, button_back=43)
    context = JoystickMappingContext(joystick=Joystick(fallback_input_map))

    scalar_mapping = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=Button.START,
        button_negative=Button.A,
    )
    with pytest.raises(ValueError, match="button is reserved"):
        scalar_mapping.class_type(scalar_mapping, "", context)

    assert context.joystick._close_button_index == 42
    assert context.joystick._terminate_episode_button_index == 43


@pytest.mark.parametrize("mock_controller", [False], indirect=True)
def test_fallback_input_map_is_used_for_reads(monkeypatch):
    """Ensures unsupported-device reads use configured axes and buttons."""

    monkeypatch.setattr(controller, "is_controller", lambda _: False)
    fallback_input_map = JoystickControlCfg.FallbackInputMapCfg(
        button_a=11,
        thumbstick_left_x=12,
        trigger_left=13,
    )
    joystick = Joystick(fallback_input_map)
    monkeypatch.setattr(joystick._joystick, "get_axis", lambda index: {12: 0.25, 13: -0.5}[index])
    monkeypatch.setattr(joystick._joystick, "get_button", lambda index: index == 11)

    assert joystick.read_thumbstick(ThumbstickAxis.LS_X) == 0.25
    assert joystick.read_trigger(Trigger.LT) == 0.25
    assert joystick.read_button(Button.A)


def test_controller_dpad_is_read_as_hat_axis(mock_controller, monkeypatch):
    """Ensures SDL controller D-pad buttons have the same API as a raw joystick hat."""
    if not mock_controller:
        pytest.skip("This assertion applies to pygame Controller devices.")

    joystick = Joystick()
    pressed = {pygame.CONTROLLER_BUTTON_DPAD_UP, pygame.CONTROLLER_BUTTON_DPAD_LEFT}
    monkeypatch.setattr(joystick._controller, "get_button", lambda index: index in pressed)

    assert joystick.read_hat("x") == -1.0
    assert joystick.read_hat("y") == 1.0


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_fallback_input_map_rejects_reused_analog_axis():
    """Ensures thumbsticks and triggers cannot use the same joystick axis."""

    with pytest.raises(ValueError, match="thumbstick/trigger axis 2 already assigned"):
        JoystickControlCfg.FallbackInputMapCfg(thumbstick_left_x=2)


@pytest.mark.parametrize("mock_controller", [False], indirect=True)
def test_fallback_reserved_events_and_help_use_resolved_indices(
    mock_manager_based_env_without_actions,
    monkeypatch,
):
    """Ensures fallback event handling and help agree with overridden indices."""

    monkeypatch.setattr(controller, "is_controller", lambda _: False)

    # Remap reserved buttons.
    cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(button_start=42, button_back=43),
    )
    control = cfg.class_type(mock_manager_based_env_without_actions, cfg)
    joystick = control._context.joystick

    # Create mock button-press events.
    new_close_event = pygame.event.Event(pygame.JOYBUTTONDOWN, button=42)
    new_terminate_event = pygame.event.Event(pygame.JOYBUTTONDOWN, button=43)
    no_longer_close_event = pygame.event.Event(
        pygame.JOYBUTTONDOWN,
        button=JoystickControlCfg.FallbackInputMapCfg().button_start,
    )

    # Ensure reserved buttons were overridden.
    assert joystick.is_close_event(new_close_event)
    assert joystick.is_terminate_episode_event(new_terminate_event)
    # Ensure previously reserved button is no longer reserved.
    assert not joystick.is_close_event(no_longer_close_event)
    # Ensure overridden buttons will be shown on screen.
    assert control._get_reserved_info() == [
        ("Close application", "Button 42"),
        ("Terminate episode", "Button 43"),
    ]


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_cannot_map_key_twice():
    """Ensures keys are only mapped once."""

    # Duplicate keys in same mapping.
    context_1 = KeyboardMappingContext()
    mapping_1_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_0,
    )
    with pytest.raises(ValueError, match="key is already mapped"):
        mapping_1_cfg.class_type(mapping_1_cfg, "", context_1)

    # Duplicate keys across mappings.
    context_2 = KeyboardMappingContext()
    mapping_2a_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_1,
    )
    mapping_2b_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_2,
    )
    mapping_2a_cfg.class_type(mapping_2a_cfg, "", context_2)
    with pytest.raises(ValueError, match="key is already mapped"):
        mapping_2b_cfg.class_type(mapping_2b_cfg, "", context_2)

    # Duplicate keys across scalar and modifier mappings.
    context_3 = KeyboardMappingContext()
    mapping_3a_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_1,
    )
    mapping_3b_cfg = KeyboardControlCfg.ScaleModifierMappingCfg(
        key=Key.KEY_0,
    )
    mapping_3a_cfg.class_type(mapping_3a_cfg, "", context_3)
    with pytest.raises(ValueError, match="key is already mapped"):
        mapping_3b_cfg.class_type(mapping_3b_cfg, "", context_3)


def test_cannot_map_axis_twice():
    """Ensures axes are only mapped once."""

    mapping_1_cfg = JoystickControlCfg.ScalarActionThumbstickMappingCfg(
        axis=ThumbstickAxis.LS_X,
    )
    mapping_2_cfg = JoystickControlCfg.ScalarActionThumbstickMappingCfg(
        axis=ThumbstickAxis.LS_X,
    )
    context = create_mapping_context_with_fallback()
    mapping_1_cfg.class_type(mapping_1_cfg, "", context)
    with pytest.raises(ValueError, match="axis is already mapped"):
        mapping_2_cfg.class_type(mapping_2_cfg, "", context)


@pytest.mark.parametrize(
    ("axis", "axis_synonym"),
    (
        (ThumbstickAxis.LS_X, ThumbstickAxis.L3_X),
        (ThumbstickAxis.RS_Y, ThumbstickAxis.R3_Y),
        (Trigger.LT, Trigger.L2),
        (Trigger.RT, Trigger.R2),
    ),
)
def test_cannot_map_cross_convention_axis_synonyms(axis, axis_synonym):
    """Ensures cross-convention names cannot map the same physical axis."""

    context = create_mapping_context_with_fallback()
    context.joystick.reserve_analog(axis, context.naming_convention)

    with pytest.raises(ValueError, match="axis is already mapped"):
        context.joystick.reserve_analog(axis_synonym, context.naming_convention)


@pytest.mark.parametrize("is_right_positive", (True, False))
def test_trigger_mapping_normalizes_and_pairs_backend_inputs(monkeypatch, mock_controller, is_right_positive):
    """Ensures trigger endpoints are normalized, paired, directed, and scaled."""

    context = create_mapping_context_with_fallback()
    context.scale_factors.append(0.25)
    mapping_cfg = JoystickControlCfg.ScalarActionTriggerMappingCfg(
        is_right_positive=is_right_positive,
        magnitude=2.0,
    )
    mapping = mapping_cfg.class_type(mapping_cfg, "", context)
    positive_index = context.joystick._get_analog_index(mapping.trigger_positive)
    negative_index = context.joystick._get_analog_index(mapping.trigger_negative)

    # Raw values returned from pygame, before any rescaling by the Joystick wrapper.
    released_value, fully_pressed_value = (0, 32767) if mock_controller else (-1.0, 1.0)
    # Mock values start released.
    trigger_values = {
        positive_index: released_value,
        negative_index: released_value,
    }
    # Patch pygame function to use the mock values.
    pygame_backend = context.joystick._controller if mock_controller else context.joystick._joystick
    monkeypatch.setattr(pygame_backend, "get_axis", lambda axis_index: trigger_values[axis_index])

    # Both released gives not output.
    assert mapping.values == pytest.approx((0.0,))

    # Mock press only positive trigger fully.
    trigger_values[positive_index] = fully_pressed_value
    # A fully pressed positive or negative trigger reaches the scaled magnitude.
    assert mapping.values == pytest.approx((0.5,))

    # Same as above but only negative is pressed.
    trigger_values[positive_index] = released_value
    trigger_values[negative_index] = fully_pressed_value
    assert mapping.values == pytest.approx((-0.5,))

    # Ensure pressing both cancels each other out.
    trigger_values[positive_index] = fully_pressed_value
    assert mapping.values == pytest.approx((0.0,))


def test_cannot_map_hat_twice():
    """Ensures hats are only mapped once."""

    mapping_1_cfg = JoystickControlCfg.ScalarActionHatMappingCfg(
        axis="x",
    )
    mapping_2_cfg = JoystickControlCfg.ScalarActionHatMappingCfg(
        axis="x",
    )
    context = create_mapping_context_with_fallback()
    mapping_1_cfg.class_type(mapping_1_cfg, "", context)
    with pytest.raises(ValueError, match="hat is already mapped"):
        mapping_2_cfg.class_type(mapping_2_cfg, "", context)


def test_cannot_map_button_twice():
    """Ensures buttons are only mapped once."""

    # Duplicate buttons in same mapping.
    context_1 = create_mapping_context_with_fallback()
    mapping_1_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=Button.A,
        button_negative=Button.A,
    )
    with pytest.raises(ValueError, match="button is already mapped"):
        mapping_1_cfg.class_type(mapping_1_cfg, "", context_1)

    # Duplicate buttons across mappings.
    context_2 = create_mapping_context_with_fallback()
    mapping_2a_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=Button.A,
        button_negative=Button.B,
    )
    mapping_2b_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=Button.A,
        button_negative=Button.X,
    )
    mapping_2a_cfg.class_type(mapping_2a_cfg, "", context_2)
    with pytest.raises(ValueError, match="button is already mapped"):
        mapping_2b_cfg.class_type(mapping_2b_cfg, "", context_2)

    # Duplicate buttons across scalar and modifier mappings.
    context_3 = create_mapping_context_with_fallback()
    mapping_3a_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_positive=Button.A,
        button_negative=Button.B,
    )
    mapping_3b_cfg = JoystickControlCfg.ScaleModifierMappingCfg(
        button=Button.A,
    )
    mapping_3a_cfg.class_type(mapping_3a_cfg, "", context_3)
    with pytest.raises(ValueError, match="button is already mapped"):
        mapping_3b_cfg.class_type(mapping_3b_cfg, "", context_3)


@pytest.mark.parametrize(
    ("button", "button_synonym"),
    (
        (Button.A, Button.CROSS),
        (Button.B, Button.CIRCLE),
        (Button.X, Button.SQUARE),
        (Button.Y, Button.TRIANGLE),
        (Button.LB, Button.L1),
        (Button.RB, Button.R1),
        (Button.XBOX, Button.PS),
        (Button.LS, Button.L3),
        (Button.RS, Button.R3),
    ),
)
def test_cannot_map_cross_convention_button_synonyms(button, button_synonym):
    """Ensures cross-convention names cannot map the same physical button."""

    context = create_mapping_context_with_fallback()
    context.joystick._is_controller = True
    context.joystick.reserve_button(button, context.naming_convention)

    with pytest.raises(ValueError, match="button is already mapped"):
        context.joystick.reserve_button(button_synonym, context.naming_convention)


def test_toggle_button_is_latching(mock_manager_based_env_with_single_action):
    """Ensures button in toggle mode is latched after button release."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=1.0,
                mode="toggle",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert output during button press.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == (1.0,)

    # Assert output after button release.
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == (1.0,)


def test_hold_button_is_not_latching(mock_manager_based_env_with_single_action, monkeypatch):
    """Ensures button in hold mode is not latched after button release."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=1.0,
                mode="hold",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert output during button press.
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_button", lambda b: b == Button.A)
    assert control.get_action() == (1.0,)

    # Assert no output after button release.
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_button", lambda _: False)
    assert control.get_action() == (0.0,)


def test_toggle_button_presses_reset_output(mock_manager_based_env_with_single_action):
    """Asserts output of button in hold mode is reset after two button presses."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=1.0,
                mode="toggle",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert output after press and release release.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == (1.0,)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == (1.0,)

    # Assert no output after second press and release release.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == (0.0,)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == (0.0,)


def test_joystick_magnitude_is_used(mock_manager_based_env_with_single_action):
    """Asserts joystick mapping output is scaled to the correct magnitude."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=3.14,
                mode="toggle",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert positive scaled output during positive button press.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == pytest.approx(3.14)

    # Reset output.
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    control.get_action()
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    control.get_action()
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == (0.0,)

    # Assert negative scaled output during negative button press.
    post_button_event(scalar_mapping._context.joystick, Button.B, True)
    assert control.get_action() == pytest.approx(-3.14)


def test_toggle_buttons_can_switch_output_sign_without_reset(mock_manager_based_env_with_single_action):
    """Ensure pressing the alternating buttons changes output."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=1.23,
                mode="toggle",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert positive output after positive button press.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == pytest.approx(1.23)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == pytest.approx(1.23)

    # Assert negative output after negative button press.
    post_button_event(scalar_mapping._context.joystick, Button.B, True)
    assert control.get_action() == pytest.approx(-1.23)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == pytest.approx(-1.23)

    # Assert positive output again after positive button press.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == pytest.approx(1.23)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == pytest.approx(1.23)

    # Assert no output after positive button press.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    assert control.get_action() == (0.0,)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == (0.0,)


def test_hold_both_buttons_in_hold_mode_results_in_no_output(mock_manager_based_env_with_single_action, monkeypatch):
    """Asserts holding both buttons cancel out in hold mode."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=1.0,
                mode="hold",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert no output when both are pressed.
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_button", lambda _: True)
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_button", lambda _: False)
    assert control.get_action() == (0.0,)


def test_hold_both_buttons_in_toggle_mode_results_in_no_output(mock_manager_based_env_with_single_action):
    """Asserts holding both buttons cancel out in toggle mode."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.B,
                magnitude=1.0,
                mode="toggle",
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionButtonMapping)
    )

    # Assert no output before button press.
    assert control.get_action() == (0.0,)

    # Assert no output when both are pressed.
    post_button_event(scalar_mapping._context.joystick, Button.A, True)
    post_button_event(scalar_mapping._context.joystick, Button.B, True)
    assert control.get_action() == (0.0,)
    post_button_event(scalar_mapping._context.joystick, Button.A, False)
    post_button_event(scalar_mapping._context.joystick, Button.B, False)
    assert control.get_action() == (0.0,)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_toggle_modifier_is_latching(mock_manager_based_env_without_actions):
    """Ensures modifier in toggle mode is latched after key release."""

    env = mock_manager_based_env_without_actions

    control_cfg = KeyboardControlCfg(
        modifier_mappings={
            "modifier": KeyboardControlCfg.ScaleModifierMappingCfg(
                mode="toggle",
                scaling=0.33,
                key=Key.KEY_0,
            ),
        }
    )
    control = control_cfg.class_type(env, control_cfg)

    mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, KeyboardScaleModifierMapping)
    )

    # Validate initial scaling.
    assert control._context.scale_factors == [1.0]
    assert control._context.scaling == 1.0

    # Mock key press.
    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Validate modified scaling during key press.
    assert control._context.scale_factors == pytest.approx((0.33,))
    assert control._context.scaling == pytest.approx(0.33)

    # Mock key release.
    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)))

    # Validate modified scaling after key release.
    assert control._context.scale_factors == pytest.approx((0.33,))
    assert control._context.scaling == pytest.approx(0.33)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_hold_modifier_is_not_latching(mock_manager_based_env_without_actions):
    """Ensures modifier in hold mode is not latched after key release."""

    env = mock_manager_based_env_without_actions

    control_cfg = KeyboardControlCfg(
        modifier_mappings={
            "modifier": KeyboardControlCfg.ScaleModifierMappingCfg(
                mode="hold",
                scaling=0.67,
                key=Key.KEY_0,
            ),
        }
    )
    control = control_cfg.class_type(env, control_cfg)

    mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, KeyboardScaleModifierMapping)
    )

    # Validate initial scaling.
    assert control._context.scale_factors == [
        1.0,
    ]
    assert control._context.scaling == 1.0

    # Mock key press.
    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Validate modified scaling during key press.
    assert control._context.scale_factors == pytest.approx((0.67,))
    assert control._context.scaling == pytest.approx(0.67)

    # Mock key release.
    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)))

    # Validate original scaling after key release.
    assert control._context.scale_factors == [
        1.0,
    ]
    assert control._context.scaling == 1.0


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_scale_is_product_of_multiple_modifiers(mock_manager_based_env_without_actions):
    """Ensures multiple modifiers contribute to the total scaling."""

    env = mock_manager_based_env_without_actions

    control_cfg = KeyboardControlCfg(
        modifier_mappings={
            "modifier_1": KeyboardControlCfg.ScaleModifierMappingCfg(
                mode="hold",
                scaling=0.5,
                key=Key.KEY_0,
            ),
            "modifier_2": KeyboardControlCfg.ScaleModifierMappingCfg(
                mode="hold",
                scaling=1.5,
                key=Key.KEY_1,
            ),
        }
    )
    control = control_cfg.class_type(env, control_cfg)

    # Validate initial scaling.
    assert control._context.scale_factors == [1.0, 1.0]
    assert control._context.scaling == 1.0

    # Toggle modifiers.
    for _, mapping in control._modifier_mappings:
        assert isinstance(mapping, KeyboardScaleModifierMapping)
        mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Validate modified scaling.
    assert control._context.scale_factors == pytest.approx((0.5, 1.5))
    assert control._context.scaling == pytest.approx(0.75)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_keyboard_scaling_is_applied_before_mappings_are_read(mock_manager_based_env_with_single_action):
    """Ensures the keyboard scaling is up-to-date before being used."""

    env = mock_manager_based_env_with_single_action

    control_cfg = KeyboardControlCfg(
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_2,
                key_decrease=Key.KEY_1,
                min_value=None,
                max_value=None,
                increment=1.0,
            ),
        },
        modifier_mappings={
            "modifier": KeyboardControlCfg.ScaleModifierMappingCfg(
                mode="hold",
                scaling=1.5,
                key=Key.KEY_3,
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, KeyboardScalarActionMapping)
    )
    modifier_mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, KeyboardScaleModifierMapping)
    )

    # Ensure scaling is not modified.
    assert control.get_action() == (0.0,)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)), should_increase=True)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)), should_increase=True)
    assert control.get_action() == (1.0,)

    # Enable modifier.
    modifier_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Ensure scaling is modified.
    assert control.get_action() == (1.0,)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)), should_increase=True)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)), should_increase=True)
    assert control.get_action() == pytest.approx((2.5,))


def test_joystick_scaling_is_applied_before_mappings_are_read(mock_manager_based_env_with_single_action, monkeypatch):
    """Ensures the joystick scaling is up-to-date before being used."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.LS_X,
                magnitude=1.0,
            ),
        },
        modifier_mappings={
            "modifier": JoystickControlCfg.ScaleModifierMappingCfg(
                mode="hold",
                scaling=1.5,
                button=Button.X,
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionThumbstickMapping)
    )
    modifier_mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, JoystickScaleModifierMapping)
    )

    # Ensure scaling is not modified.
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 1.0)
    assert control.get_action() == (1.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 0.0)
    assert control.get_action() == (0.0,)

    # Enable modifier.
    monkeypatch.setattr(modifier_mapping._context.joystick, "read_button", lambda _: True)

    # Ensure scaling is modified.
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 1.0)
    assert control.get_action() == (1.5,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 0.0)
    assert control.get_action() == (0.0,)


def test_joystick_magnitude_is_combined_with_modifier_scaling(mock_manager_based_env_with_single_action, monkeypatch):
    """Ensures the joystick magnitude and modifier scaling is combined."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.LS_X,
                magnitude=2.0,
            ),
        },
        modifier_mappings={
            "modifier": JoystickControlCfg.ScaleModifierMappingCfg(
                mode="hold",
                scaling=1.5,
                button=Button.X,
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionThumbstickMapping)
    )
    modifier_mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, JoystickScaleModifierMapping)
    )

    # Ensure output is only scaled by the magnitude.
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 1.0)
    assert control.get_action() == (2.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 0.0)
    assert control.get_action() == (0.0,)

    # Enable modifier.
    monkeypatch.setattr(modifier_mapping._context.joystick, "read_button", lambda _: True)

    # Ensure scaling is modified by magnitude and modifier scaling.
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 1.0)
    assert control.get_action() == (3.0,)
    monkeypatch.setattr(scalar_mapping._context.joystick, "read_thumbstick", lambda _: 0.0)
    assert control.get_action() == (0.0,)


def test_joystick_naming_convention_can_be_changed(mock_manager_based_env_with_single_action):
    """Ensures the specified naming convention is used."""

    env = mock_manager_based_env_with_single_action

    xbox_control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        joystick_naming_convention="Xbox Series X",
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.A,
                button_negative=Button.A,
            ),
        },
    )
    playstation_control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        joystick_naming_convention="Playstation 5",
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.CROSS,
                button_negative=Button.CROSS,
            ),
        },
    )

    with pytest.raises(ValueError, match="Cannot map button 'A'"):
        xbox_control_cfg.class_type(env, xbox_control_cfg)
    with pytest.raises(ValueError, match="Cannot map button 'Cross'"):
        playstation_control_cfg.class_type(env, playstation_control_cfg)


def test_relative_task_space_position_has_correct_output(
    mock_manager_based_env_with_relative_task_space_action, monkeypatch
):
    """Ensures task-space position mapping using relative actions works."""

    env = mock_manager_based_env_with_relative_task_space_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action_term": JoystickControlCfg.PositionActionMappingCfg(
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_X,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_Y,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.RS_X,
                    magnitude=7.0,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    position_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPositionActionMapping)
    )
    x_mapping = position_mapping._x
    y_mapping = position_mapping._y
    z_mapping = position_mapping._z
    assert isinstance(x_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(y_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(z_mapping, JoystickScalarActionThumbstickMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(
        control._context.joystick,
        "read_thumbstick",
        lambda axis: axis == ThumbstickAxis.LS_X or axis == ThumbstickAxis.RS_X,
    )

    assert control.get_action() == pytest.approx((3.0, 0.0, 7.0))


def test_absolute_task_space_position_has_correct_output(
    mock_manager_based_env_with_absolute_task_space_action, monkeypatch
):
    """Ensures task-space position mapping using relative actions works."""

    env = mock_manager_based_env_with_absolute_task_space_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action_term": JoystickControlCfg.PositionActionMappingCfg(
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_X,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_Y,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.RS_X,
                    magnitude=7.0,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    position_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPositionActionMapping)
    )
    x_mapping = position_mapping._x
    y_mapping = position_mapping._y
    z_mapping = position_mapping._z
    assert isinstance(x_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(y_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(z_mapping, JoystickScalarActionThumbstickMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(
        control._context.joystick,
        "read_thumbstick",
        lambda axis: axis == ThumbstickAxis.LS_X or axis == ThumbstickAxis.RS_X,
    )

    action_initial_position = (1.2, 3.4, 5.6)
    action_scale = 0.5
    assert control.get_action() == pytest.approx(
        (
            action_initial_position[0] / action_scale + 3.0,
            action_initial_position[1] / action_scale,
            action_initial_position[2] / action_scale + 7.0,
        )
    )


def test_relative_task_space_pose_has_correct_output(
    mock_manager_based_env_with_relative_task_space_action, monkeypatch
):
    """Ensures task-space pose mapping using relative actions works."""

    env = mock_manager_based_env_with_relative_task_space_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action_term": JoystickControlCfg.PoseActionMappingCfg(
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_X,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_Y,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.RS_X,
                    magnitude=7.0,
                ),
                rot_x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.RS_Y,
                    magnitude=0.3,
                ),
                rot_y=JoystickControlCfg.ScalarActionHatMappingCfg(
                    axis="x",
                    magnitude=0.5,
                ),
                rot_z=JoystickControlCfg.ScalarActionHatMappingCfg(
                    axis="y",
                    magnitude=0.7,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    pose_mapping = next(mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPoseMapping))
    x_mapping = pose_mapping._x
    y_mapping = pose_mapping._y
    z_mapping = pose_mapping._z
    rot_x_mapping = pose_mapping._rot_x
    rot_y_mapping = pose_mapping._rot_y
    rot_z_mapping = pose_mapping._rot_z
    assert isinstance(x_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(y_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(z_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(rot_x_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(rot_y_mapping, JoystickScalarActionHatMapping)
    assert isinstance(rot_z_mapping, JoystickScalarActionHatMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(
        control._context.joystick,
        "read_thumbstick",
        lambda axis: axis == ThumbstickAxis.LS_X or axis == ThumbstickAxis.RS_X,
    )
    monkeypatch.setattr(control._context.joystick, "read_hat", lambda axis: axis == "x")

    assert control.get_action() == pytest.approx((3.0, 0.0, 7.0, 0.0, 0.5, 0.0))


def test_absolute_task_space_pose_has_correct_output(
    mock_manager_based_env_with_absolute_task_space_action, monkeypatch
):
    """Ensures task-space pose mapping using relative actions works.

    The quaternion math could be tested more rigorously than this.
    """

    env = mock_manager_based_env_with_absolute_task_space_action

    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(),
        action_mappings={
            "action_term": JoystickControlCfg.PoseActionMappingCfg(
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_X,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.LS_Y,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.RS_X,
                    magnitude=7.0,
                ),
                rot_x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.RS_Y,
                    magnitude=0.3,
                ),
                rot_y=JoystickControlCfg.ScalarActionHatMappingCfg(
                    axis="x",
                    magnitude=0.5,
                ),
                rot_z=JoystickControlCfg.ScalarActionHatMappingCfg(
                    axis="y",
                    magnitude=0.7,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    pose_mapping = next(mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPoseMapping))
    x_mapping = pose_mapping._x
    y_mapping = pose_mapping._y
    z_mapping = pose_mapping._z
    rot_x_mapping = pose_mapping._rot_x
    rot_y_mapping = pose_mapping._rot_y
    rot_z_mapping = pose_mapping._rot_z
    assert isinstance(x_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(y_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(z_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(rot_x_mapping, JoystickScalarActionThumbstickMapping)
    assert isinstance(rot_y_mapping, JoystickScalarActionHatMapping)
    assert isinstance(rot_z_mapping, JoystickScalarActionHatMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(
        control._context.joystick,
        "read_thumbstick",
        lambda axis: axis == ThumbstickAxis.LS_X or axis == ThumbstickAxis.RS_X,
    )
    monkeypatch.setattr(control._context.joystick, "read_hat", lambda axis: axis == "x")

    action_initial_position = (1.2, 3.4, 5.6)
    action_initial_rotation = (0.0, 0.11, 0.0)
    action_scale = 0.5
    assert control.get_action() == pytest.approx(
        (
            action_initial_position[0] / action_scale + 3.0,
            action_initial_position[1] / action_scale,
            action_initial_position[2] / action_scale + 7.0,
            action_initial_rotation[0] / action_scale,
            action_initial_rotation[1] / action_scale + 0.5,
            action_initial_rotation[2] / action_scale,
        )
    )


@pytest.mark.parametrize(
    "device,mock_controller",
    [
        pytest.param("keyboard", True, id="keyboard"),
        pytest.param("joystick", True, id="controller"),
        pytest.param("joystick", False, id="joystick"),
    ],
    indirect=["mock_controller"],
)
@pytest.mark.parametrize("command", ["absolute_position", "relative_position", "velocity"])
@pytest.mark.parametrize("scale", [2.0, (2.0, 0.5, 4.0)])
def test_cylindrical_mapping_handles_position_and_velocity(panda_action_env, monkeypatch, device, command, scale):
    cfg_type = BoomTipVelocityActionCfg if command == "velocity" else BoomTipPositionActionCfg
    action_cfg = cfg_type(
        asset_name="robot",
        chain_name="arm",
        slew_joint_name="panda_joint3",
        scale=scale,
        use_relative_targets=command == "relative_position",
    )
    action = (
        BoomTipVelocityAction(action_cfg, panda_action_env)
        if isinstance(action_cfg, BoomTipVelocityActionCfg)
        else BoomTipPositionAction(action_cfg, panda_action_env)
    )
    q = [0.0] * action._num_joints
    q[action._theta_joint_index] = 7.2
    reference = agx.AffineMatrix4x4(agx.Quat(0.7, agx.Vec3.Y_AXIS()), agx.Vec3(1.0, -2.0, 3.0))
    position = agx.Vec3(-3.0, 4.0, -2.0)
    monkeypatch.setattr(action, "_get_current_q", lambda: q)
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: reference)
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), reference.transformPoint(position)))

    if device == "keyboard":
        context = KeyboardMappingContext()
        scalar_cfgs = [
            KeyboardControlCfg.ScalarActionMappingCfg(key_increase=up, key_decrease=down, increment=increment)
            for up, down, increment in (
                (Key.KEY_2, Key.KEY_1, 0.25),
                (Key.KEY_4, Key.KEY_3, 0.5),
                (Key.KEY_6, Key.KEY_5, 0.75),
            )
        ]
        mapping_cfg = KeyboardControlCfg.CylindricalActionMappingCfg(
            r=scalar_cfgs[0], theta=scalar_cfgs[1], z=scalar_cfgs[2]
        )
    else:
        context = create_mapping_context_with_fallback()
        scalar_cfgs = [
            JoystickControlCfg.ScalarActionThumbstickMappingCfg(axis=axis)
            for axis in (ThumbstickAxis.LS_X, ThumbstickAxis.LS_Y, ThumbstickAxis.RS_X)
        ]
        mapping_cfg = JoystickControlCfg.CylindricalActionMappingCfg(
            r=scalar_cfgs[0], theta=scalar_cfgs[1], z=scalar_cfgs[2]
        )

    mapping = mapping_cfg.class_type(mapping_cfg, "tip", context, action)
    assert isinstance(mapping, CylindricalActionMapping)
    factors = scale if isinstance(scale, tuple) else (scale,) * 3
    current = (5.0, 7.2, -2.0)
    neutral = tuple(value / factor for value, factor in zip(current, factors))
    assert mapping.values == pytest.approx(neutral if command == "absolute_position" else (0.0, 0.0, 0.0))
    assert mapping.info.startswith("r: ")
    assert ", theta: " in mapping.info
    assert ", z: " in mapping.info

    if device == "keyboard":
        for scalar in (mapping._r, mapping._theta, mapping._z):
            assert isinstance(scalar, KeyboardScalarActionMapping)
            scalar._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)), should_increase=True)
    else:
        assert isinstance(context, JoystickMappingContext)
        inputs = {ThumbstickAxis.LS_X: 0.25, ThumbstickAxis.LS_Y: 0.5, ThumbstickAxis.RS_X: 0.75}
        monkeypatch.setattr(context.joystick, "read_thumbstick", inputs.__getitem__)

    offsets = (0.25, 0.5, 0.75)
    expected = tuple(value + offset for value, offset in zip(neutral, offsets))
    assert mapping.values == pytest.approx(expected if command == "absolute_position" else offsets)

    action.process_actions(torch.tensor(mapping.values, device=action.device))
    if command == "velocity":
        assert action.processed_actions.tolist() == pytest.approx(
            [offset * factor for offset, factor in zip(offsets, factors)]
        )
    else:
        # Both position modes resolve to the same physical target after action scaling.
        target = cast(BoomTipPositionAction, action)._target
        assert target.slew_position == pytest.approx(7.2 + 0.5 * factors[1])
        target_position = target.position_b
        local_target = reference.inverse().transformPoint(target_position)
        assert agx.Vec3(local_target.x(), local_target.y(), 0.0).length() == pytest.approx(5.0 + 0.25 * factors[0])
        assert local_target.z() == pytest.approx(-2.0 + 0.75 * factors[2])

    # Absolute commands must follow the latest measured state without caching it.
    q[action._theta_joint_index] = 7.8
    position = agx.Vec3(0.0, 6.0, 1.0)
    moved_neutral = tuple(value / factor for value, factor in zip((6.0, 7.8, 1.0), factors))
    moved_expected = tuple(value + offset for value, offset in zip(moved_neutral, offsets))
    assert mapping.values == pytest.approx(moved_expected if command == "absolute_position" else offsets)

    if device == "joystick":
        assert isinstance(context, JoystickMappingContext)
        monkeypatch.setattr(context.joystick, "read_thumbstick", lambda axis: 0.0)
    mapping.reset()
    assert mapping.values == pytest.approx(moved_neutral if command == "absolute_position" else (0.0, 0.0, 0.0))


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
def test_cylindrical_mapping_rejects_cartesian_action(panda_action_env):
    action_cfg = TaskSpacePositionActionCfg(asset_name="robot", chain_name="arm")
    action = action_cfg.class_type(action_cfg, panda_action_env)
    mapping_cfg = KeyboardControlCfg.CylindricalActionMappingCfg(
        r=KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_2, key_decrease=Key.KEY_1),
        theta=KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_4, key_decrease=Key.KEY_3),
        z=KeyboardControlCfg.ScalarActionMappingCfg(key_increase=Key.KEY_6, key_decrease=Key.KEY_5),
    )
    with pytest.raises(TypeError, match="requires a boom-tip position or velocity action"):
        mapping_cfg.class_type(mapping_cfg, "tip", KeyboardMappingContext(), action)


@pytest.mark.parametrize("mock_controller", [True], indirect=True)
@pytest.mark.parametrize("scaling", [1.0, 0.2])
@pytest.mark.parametrize("initial_value", [-1, 1])
def test_keyboard_binary_toggle_changes_once_per_press(keyboard_dispatcher, scaling, initial_value):
    cfg = KeyboardControlCfg.BinaryActionMappingCfg(key=Key.KEY_O, initial_value=initial_value)
    context = KeyboardMappingContext()
    context.scale_factors.append(scaling)
    mapping = cfg.class_type(cfg, "gripper", context)
    assert mapping.values == (initial_value,)
    assert mapping.info == "Toggle -1/+1: O"
    for expected in [-initial_value, initial_value, -initial_value]:
        keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
        assert mapping.values == (expected,)
        keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
        assert mapping.values == (expected,)
        keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, False)
        assert mapping.values == (expected,)
    keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
    mapping.reset()
    keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
    assert mapping.values == (initial_value,)
    keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, False)
    keyboard_dispatcher.keyboard(Key.KEY_O.value, 0, 0, 0, True)
    assert mapping.values == (-initial_value,)
    mapping.reset()
    assert mapping.values == (initial_value,)
    with pytest.raises(ValueError, match="key is already mapped"):
        cfg.class_type(cfg, "duplicate", context)


@pytest.mark.parametrize("scaling", [1.0, 0.2])
@pytest.mark.parametrize("initial_value", [-1, 1])
def test_joystick_binary_toggle_changes_once_per_press(
    mock_manager_based_env_with_single_action, scaling, initial_value
):
    cfg = JoystickControlCfg.BinaryActionMappingCfg(button=Button.A, initial_value=initial_value)
    control_cfg = JoystickControlCfg(
        fallback_input_map=JoystickControlCfg.FallbackInputMapCfg(), action_mappings={"action": cfg}
    )
    control = control_cfg.class_type(mock_manager_based_env_with_single_action, control_cfg)
    context = control._context
    context.scale_factors.append(scaling)
    mapping = dict(control._action_mappings)["action"]
    assert mapping.values == (initial_value,)
    assert "Toggle" in mapping.info
    for expected in [-initial_value, initial_value, -initial_value]:
        post_button_event(context.joystick, Button.A, True)
        control.get_action()
        assert mapping.values == (expected,)
        assert mapping.values == (expected,)
        control.get_action()
        post_button_event(context.joystick, Button.A, False)
        control.get_action()
        assert mapping.values == (expected,)
    post_button_event(context.joystick, Button.A, True)
    control.get_action()
    control.reset()
    assert control.get_action() == (initial_value,)
    post_button_event(context.joystick, Button.A, False)
    post_button_event(context.joystick, Button.A, True)
    assert control.get_action() == (-initial_value,)
    mapping.reset()
    assert mapping.values == (initial_value,)
    with pytest.raises(ValueError, match="button is already mapped"):
        cfg.class_type(cfg, "duplicate", context)
