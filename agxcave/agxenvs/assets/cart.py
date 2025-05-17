from dataclasses import dataclass, field
from typing import Tuple

@dataclass
class CartCfg:
    """
    All tunables for the pushable cart and its prismatic track.
    """
    size: float = 0.2                          # half‐extent of the box
    x: float = 1.8
    y: float = 0.1
    z_range: Tuple[float, float] = (1.4, 2.2)
    axis: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    track_range: Tuple[float, float] = (0.0, 1.5)
    speed: float = -1.0
    force: float = 2000.0

CART_CFG = CartCfg()