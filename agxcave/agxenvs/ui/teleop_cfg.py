from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard control system"""

    @configclass
    class JointKeyMappingCfg:
        """Configuration for a single joint's keyboard mapping"""

        key_positive: str | int = MISSING
        key_negative: str | int = MISSING
        doc: str = MISSING
        increment: float = 0.1
        max_value: float = 1.0
        min_value: float = -1.0

    joint_mappings: dict[str, JointKeyMappingCfg] = MISSING
    hold_time: float = 0.1


@configclass
class JoystickControlCfg:
    @configclass
    class JointAxisMappingCfg:
        # --- For Analog Stick/Trigger Control ---
        axis_id: int | None = None  # The axis number for analog control.
        deadzone: float = 0.10
        # --- For D-Pad (Hat Switch) Control ---
        hat_axis: str | None = None  # 'x' or 'y' for D-Pad control.
        increment: float = 0.05  # Step size for D-Pad.
        # ------ For buttons (R1, L1, X, O) ----
        button_positive: int | None = None
        button_negative: int | None = None
        # --- Common parameters ---
        max_value: float = 1.0
        min_value: float = -1.0
        doc: str = ""

    joint_mappings: dict[str, JointAxisMappingCfg] = MISSING


@configclass
class CartesianJoystickControlCfg(JoystickControlCfg):
    position_step: float = 0.002
    rotation_step: float = 1.5
    deadzone: float = 0.10
    workspace_min: tuple[float, float, float] = (-0.3, -0.4, 0.05)
    workspace_max: tuple[float, float, float] = (1.0, 0.4, 0.8)
    arm_action_name: str = "arm_action"
    gripper_action_name: str = "gripper_action"


@configclass
class TeleopDeviceCfg:
    mode: str = "keyboard"  # "keyboard", "joystick", …
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg | None = None
