# Karam Daaboul | daaboul@fzi.de


def filter_teleoperation_by_actions(teleop_cfg, action_manager_cfg):
    """Filter teleoperation configuration to match available actions.

    Args:
        teleop_cfg: Teleoperation configuration
        action_manager_cfg: Action manager configuration

    Returns:
        Filtered teleoperation configuration
    """
    # Get the list of available action names from action manager
    available_actions = []
    for attr_name in dir(action_manager_cfg):
        if not attr_name.startswith("_") and hasattr(action_manager_cfg, attr_name):
            attr_value = getattr(action_manager_cfg, attr_name)
            if attr_value is not None:  # Only include non-None actions
                available_actions.append(attr_name)

    # Filter joint mappings to only include available actions
    if hasattr(teleop_cfg, "joystick_control"):
        original_mappings = teleop_cfg.joystick_control.joint_mappings
        filtered_mappings = {
            joint_name: mapping
            for joint_name, mapping in original_mappings.items()
            if joint_name in available_actions
        }
        teleop_cfg.joystick_control.joint_mappings = filtered_mappings

    if hasattr(teleop_cfg, "keyboard_control"):
        original_mappings = teleop_cfg.keyboard_control.joint_mappings
        filtered_mappings = {
            joint_name: mapping
            for joint_name, mapping in original_mappings.items()
            if joint_name in available_actions
        }
        teleop_cfg.keyboard_control.joint_mappings = filtered_mappings

    return teleop_cfg


def create_env_cfg_with_teleoperation(
    cfg,
    teleop_cfg_keyboard,
    teleop_cfg_joystick,
    device_type: str = "joystick",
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
    cfg.scene.scene_decorator.actions_to_screen = True
    cfg.scene.scene_decorator.observations_to_screen = True
    cfg.scene.scene_decorator.rewards_to_screen = True
    cfg.terminations.max_steps.params["limit"] = 4000

    if device_type.lower() == "keyboard":
        teleop_cfg = teleop_cfg_keyboard()

    elif device_type.lower() == "joystick":
        teleop_cfg = teleop_cfg_joystick()

    else:
        raise ValueError(
            f"Unknown teleoperation device type: {device_type}. "
            "Must be 'keyboard', 'joystick', or None."
        )

    # Filter teleoperation to match available actions
    cfg.teleoperation = filter_teleoperation_by_actions(teleop_cfg, cfg.actions)

    return cfg
