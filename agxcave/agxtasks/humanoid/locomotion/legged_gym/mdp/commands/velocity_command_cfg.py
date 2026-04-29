from typing import Tuple
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg

from . import velocity_command

@configclass
class UniformVelocityCommandCfg(CommandTermCfg):
    """Configuration for Humanoid Velocity Commands."""
    class_type: type = velocity_command.UniformVelocityCommand

    # curriculum flag to turn on/off    
    curriculum: bool = True

    # This tells the class to expect a tuple, and sets a default value just in case.
    resampling_time_range: tuple[float, float] = (10.0, 10.0)
    
    @configclass
    class Ranges:
        lin_vel_x: Tuple[float, float] = (-0.5, 0.5)
        lin_vel_y: Tuple[float, float] = (-0.5, 0.5)
        ang_vel_z: Tuple[float, float] = (-1.0, 1.0)
        heading: Tuple[float, float] = (-3.14, 3.14)

    ranges: Ranges = Ranges()
    heading_command: bool = False