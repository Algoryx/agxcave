# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import Tuple
from dataclasses import MISSING

from agxcave.agxenvs.managers import CommandTermCfg
from agxcave.agxenvs.utils.configclass import configclass
from .pose_command import UniformPositionCommand

@configclass
class UniformPositionCommandCfg(CommandTermCfg):
    """
    Samples a single prismatic-joint target q ∈ [range[0], range[1]]
    once per episode and then keeps it constant.
    """
    asset_name: str = MISSING  # e.g. "robot"
    tool_name: str = MISSING   # e.g. "tool"

    @configclass
    class Ranges:
        x: Tuple[float, float] = MISSING
        y: Tuple[float, float] = MISSING
        z: Tuple[float, float] = MISSING

    ranges: Ranges = MISSING
    resampling_time_range: Tuple[float, float] = (4.0, 4.0)
    debug_vis: bool = False
    class_type: type = UniformPositionCommand