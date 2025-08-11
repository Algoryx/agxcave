
from typing import List, Sequence
from dataclasses import MISSING
import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from .log_pile import Pile
from .wood_log import Log


@configclass
class WoodLogCfg(AssetBaseCfg):
    class_type: type = Log
    diameter: float = MISSING
    length: float = MISSING
    color: List[float] | None = None


@configclass
class LogPileCfg(AssetBaseCfg):
    class_type: type = Pile
    wood_log_cfg: WoodLogCfg = MISSING

    num_logs: int = 3
    yaw: float = 0.5 * np.pi
    position: Sequence[float] = (-1.0, -4.0, 1.0)
    sigma_pos: float = 0.0
    sigma_rot: float = 0.0
