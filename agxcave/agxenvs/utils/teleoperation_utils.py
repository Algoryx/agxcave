from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnvCfg


def add_teleoperation_to_env_cfg(
    env_cfg: ManagerBasedEnvCfg,
    available_teleoperation_cfgs: dict[str, type[object]],
    device_type: str,
    show_transitions: bool = False,
    max_steps: int = 4000,
):
    """Create configuration with teleoperation support.

    Args:
        env_cfg: Environment configuration
        available_teleoperation_cfgs: dict mapping device types to teleoperation configuration classes
        device_type: E.g., "keyboard" or "joystick". Must match key in available_teleoperation_cfgs
        show_transitions: True to display actions, observations and rewards to the screen
        max_steps: Modifies termination criteria. Default value increases max_steps in most cases

    Returns:
        Environment configuration with teleoperation added
    """

    # Show transitions on screen.
    if show_transitions:
        env_cfg.scene.scene_decorator.actions_to_screen = True
        env_cfg.scene.scene_decorator.observations_to_screen = True
        env_cfg.scene.scene_decorator.rewards_to_screen = True

    # Modify termination criteria.
    env_cfg.terminations.max_steps.params["limit"] = max_steps

    TeleoperationCfg = available_teleoperation_cfgs.get(device_type)
    if TeleoperationCfg is None:
        raise ValueError(f"No teleoperation specified for device type: '{device_type}'")

    env_cfg.teleoperation = TeleoperationCfg()

    return env_cfg
