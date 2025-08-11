# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from typing import Callable, Tuple
from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg

@configclass
class JointActionCfg(ActionTermCfg):
    asset_name: str = MISSING
    class_type: type = MISSING
    control_signal: Callable = MISSING
    scale: float = 1.0
    offset: float = 0.0
    clip: Tuple[float, float] | None = None
