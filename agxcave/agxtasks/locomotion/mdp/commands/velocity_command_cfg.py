from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.command_manager import CommandTerm
from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg

from . import velocity_command


@configclass
class UniformVelocityCommandCfg(CommandTermCfg):
    """Configuration for locomotion velocity commands."""

    class_type: type[CommandTerm] = velocity_command.UniformVelocityCommand

    # Whether curriculum logic may expand command ranges during training.
    curriculum: bool = True

    resampling_time_range: tuple[float, float] = (10.0, 10.0)

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = (-0.5, 0.5)
        lin_vel_y: tuple[float, float] = (-0.5, 0.5)
        ang_vel_z: tuple[float, float] = (-1.0, 1.0)
        heading: tuple[float, float] = (-3.14, 3.14)

    ranges: Ranges = Ranges()
    heading_command: bool = False
