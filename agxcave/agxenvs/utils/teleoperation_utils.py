from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol
from dataclasses import is_dataclass, fields
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import BinaryJointActionCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import VehicleActionCfg
from agxcave.agxenvs.mdp.actions.joint_actions import JointAction
from agxcave.agxenvs.mdp.actions.binary_joint_actions import BinaryJointAction
from agxcave.agxenvs.mdp.actions.vehicle_actions import VehicleAction

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs import ManagerBasedEnvCfg


class HasScalarMappings(Protocol):
    scalar_mappings: dict[str, Any]


def filter_teleoperation_by_actions(
    env: ManagerBasedEnv,
    teleop_cfg: HasScalarMappings,
) -> HasScalarMappings:
    """Filter teleoperation configuration to match available actions.

    Parameters
    ----------
    env:
        The environment containing the action manager and action config.
    teleop_cfg:
        Teleoperation *device* config (e.g. JoystickControlCfg/KeyboardControlCfg)
        that must have a `scalar_mappings` attribute.

    Returns
    -------
    The same teleop_cfg instance, with `scalar_mappings` filtered in-place.
    """
    action_cfg = env.cfg.actions
    assert is_dataclass(action_cfg)
    assert is_dataclass(teleop_cfg)

    # Find all joints with an action and keep track of their order.
    action_joint_names: list[str] = []
    for field in fields(action_cfg):
        name = field.name
        action_term_cfg = getattr(action_cfg, name)
        term = env.action_manager.get_term(name)

        if isinstance(action_term_cfg, JointActionCfg):
            assert isinstance(term, JointAction)
            action_joint_names.extend(term.joint_names)

        elif isinstance(action_term_cfg, BinaryJointActionCfg):
            assert isinstance(term, BinaryJointAction)
            action_joint_names.extend(term.joint_names)

        elif isinstance(action_term_cfg, VehicleActionCfg):
            assert isinstance(term, VehicleAction)
            action_joint_names.extend(term.command_names)

    # Ensure mapping order matches joint order as defined in action config.
    # TODO: Sorting must mix scalar mapping with other mappings to get correct sorting of all types of mappings.
    filtered_mappings: dict[str, Any] = {}
    for joint_name in action_joint_names:
        mapping = teleop_cfg.scalar_mappings.get(joint_name)
        if mapping:
            filtered_mappings[joint_name] = mapping

    teleop_cfg.scalar_mappings = filtered_mappings
    return teleop_cfg


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    teleop_cfg_keyboard,
    teleop_cfg_joystick,
    device_type: str = "joystick",
    show_transitions: bool = False,
):
    """Create configuration with teleoperation support.

    Args:
        cfg: Environment configuration
        teleop_cfg_keyboard: Keyboard teleoperation configuration class
        teleop_cfg_joystick: Joystick teleoperation configuration class
        scene_decorator_cfg: Scene decorator configuration class
        device_type: "keyboard", "joystick"

    Returns:
        Configured environment
    """

    # Add scene decorator for teleoperation display
    if show_transitions:
        cfg.scene.scene_decorator.actions_to_screen = True
        cfg.scene.scene_decorator.observations_to_screen = True
        cfg.scene.scene_decorator.rewards_to_screen = True

    cfg.terminations.max_steps.params["limit"] = 4000

    if device_type.lower() == "keyboard":
        teleop_cfg = teleop_cfg_keyboard()

    elif device_type.lower() == "joystick":
        teleop_cfg = teleop_cfg_joystick()

    else:
        raise ValueError(f"Unknown teleoperation device type: {device_type}. Must be 'keyboard', 'joystick', or None.")

    cfg.teleoperation = teleop_cfg

    return cfg
