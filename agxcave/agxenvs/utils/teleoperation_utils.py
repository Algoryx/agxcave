from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnvCfg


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
