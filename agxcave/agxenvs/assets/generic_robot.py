# generic_robot_cfg.py
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Dict, List, Tuple, Literal, Optional


class ToolCfg:
    """Parameters for an end‐effector tool welded to the robot."""
    shape: Literal["sphere","box"] = "sphere"
    radius: float   = 0.02                                  # if sphere
    size: Tuple[float,float,float] = (0.05,0.05,0.05)       # if box
    init_position: Tuple[float,float,float] = (1.36,0.085,1.801)
    parent_link: str   = "headPlate"
    disable_collisions_with: List[str] = None  

# -----------------------------------------------------------------------------#
# Core dataclass – purely a *bag of parameters*                                #
# -----------------------------------------------------------------------------#
@dataclass
class GenericRobotCfg:
    """
    Configuration holder for GenericRobot.

    You pass an *instance* of this class into your scene/manager code.
    Nothing in AGX requires the class itself – it’s just a convenient
    bundle of joint-level defaults and actuator limits.
    """
    # --- construction --------------------------------------------------------
    class_type: type = None          # -> set when you import GenericRobot
    create_visual: bool = False

    # --- kinematics ----------------------------------------------------------
    joint_names: Tuple[str, ...] = (
        "bottom",
        "bottomMiddle",
        "middleTop",
        "topHead",
        "head",
        "headPlate",
    )
    init_joint_pos: Dict[str, float] = field(
        default_factory=lambda: {
            # neutral “folded” pose – tweak as you like
            "bottom": 0.0,
            "bottomMiddle": -0.30,
            "middleTop": 0.00,
            "topHead": 0.00,
            "head": 0.00,
            "headPlate": 0.00,
        }
    )

    # --- actuators (matches your AGX drivetrain numbers) --------------------
    # order must correspond to action_hinge_names
    action_hinge_names: Tuple[str, str] = ("bottomMiddle", "middleTop")
    hinge_force_ranges: List[float] = field(default_factory=lambda: [550.0, 450.0])
    motor_inertia: List[float] = field(default_factory=lambda: [0.046, 0.036])
    gear_ratio: List[float] = field(default_factory=lambda: [171.0, 143.0])

    # --- physics flags -------------------------------------------------------
    disable_gravity: bool = False      # set True for a high-PD test
    max_depenetration_velocity: float = 5.0

    # --- tool attachment ---------------------------------------------------
    tool_cfg: Optional[ToolCfg] = None


# -----------------------------------------------------------------------------#
# Default “vanilla” config
# -----------------------------------------------------------------------------#
GENERIC_ROBOT_CFG = GenericRobotCfg()

GENERIC_ROBOT_CFG.tool_cfg = ToolCfg(
    shape="sphere",
    radius=0.02,
    init_position=(1.36, 0.085, 1.801),
    parent_link="headPlate",
    disable_collisions_with=["headPlate"],
)