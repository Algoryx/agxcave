# Karam Daaboul | daaboul@fzi.de

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
from typing import Optional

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
        axis_id: Optional[int] = None       # The axis number for analog control.
        deadzone: float = 0.10
        # --- For D-Pad (Hat Switch) Control ---
        hat_axis: Optional[str] = None      # 'x' or 'y' for D-Pad control.
        increment: float = 0.05             # Step size for D-Pad.
        # --- Common parameters ---
        max_value: float = 1.0
        min_value: float = -1.0
        doc: str = ""
    joint_mappings: dict[str, JointAxisMappingCfg] = MISSING

@configclass
class TeleopDeviceCfg:
    mode: str = "keyboard"                      # "keyboard", "joystick", …
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg  | None = None