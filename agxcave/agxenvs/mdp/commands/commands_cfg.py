from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg

from . import pose_commands


@configclass
class UniformPositionCommandCfg(CommandTermCfg):
    class_type: type = pose_commands.UniformPositionCommand
    frame_name: str = MISSING
    position_range: dict = MISSING
    reached_threshold: float = 0.0
    """Resample a new target when the EE comes within this distance (metres). 0 = disabled."""
