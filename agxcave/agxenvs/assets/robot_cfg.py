# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import MISSING
from typing import TYPE_CHECKING

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.robot import GenericRobot
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg

@configclass
class GenericRobotCfg(ArticulationCfg):
    # point to the class that builds this articulation
    class_type: type = GenericRobot

    # auto-create visuals for each body?
    create_visual: bool = True

    # add the name of the robot
    name = "generic_robot"

    # six hinge names in the order you’ll build them
    joint_names: list[str] = [
        "bottom",
        "bottomMiddle",
        "middleTop",
        "topHead",
        "head",
        "headPlate",
    ]

    # initial angles at each hinge
    init_joint_pos: dict[str, float] = {
        "bottom":       0.0,
        "bottomMiddle": -0.30,
        "middleTop":     0.00,
        "topHead":       0.00,
        "head":          0.00,
        "headPlate":     0.00,
    }

    # The actuated joints 
    action_joints: list[str] = [
        "bottomMiddle",
        "middleTop"]
    
    # angle limits for the two driven joints
    joint_position_limits: dict[str, tuple[float, float]] = {
        "bottomMiddle": (-3.05, 0.32),
        "middleTop":    (-0.04, 3.52),
    }

    # max speeds for those same joints
    joint_velocity_limits: dict[str, tuple[float, float]] = {
        "bottomMiddle": (-5.0, 5.0),
        "middleTop":    (-5.0, 5.0),
    }

    # peak torque you’ll command
    hinge_force_ranges: list[float] = [550.0, 450.0]

    # motor inertia & gear ratio (must align with hinge order above)
    motor_inertia: list[float] = [0.046, 0.036]
    gear_ratio:      list[float] = [171.0, 143.0]

    # optional global flags
    disable_gravity:            bool  = False
    max_depenetration_velocity: float = 5.0

    @configclass
    class ToolCfg:
        """Optional end-effector tool welded to one link."""
        shape: str                                        = "sphere"     # or "box"
        radius: float                                     = 0.02         # if sphere
        size: tuple[float, float, float]                 = (0.05, 0.05, 0.05)  # if box
        init_position: tuple[float, float, float]        = (0.0, 0.0, 0.0)
        parent_link: str                                  = ""
        disable_collisions_with: list[str]                = []

    tool_cfg: ToolCfg = ToolCfg(
        shape="sphere",
        radius=0.02,
        init_position=(1.36, 0.085, 1.801),
        parent_link="headPlate",
        disable_collisions_with=["headPlate"],
    )

GENERIC_ROBOT_CFG =  GenericRobotCfg(
                    init_state = GenericRobotCfg.InitialStateCfg(
                                pos=(0.0,0.0,0.0),
                                rot=(0.0,0.0,0.0,1.0))
               )