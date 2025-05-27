# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg

from .cart import Cart

@configclass
class CartCfg(ArticulationCfg):
    """
    Config for a prismatic‐motor‐driven cart.
    Inherits all of ArticulationCfg, then adds only the cart fields.
    """
    class_type: type       = Cart
    name: str              = "cart"

    # cart‐specific parameters
    size:        float     = None 
    x:           float     = None
    y:           float     = None
    z_range:     tuple[float, float] = None
    axis:        tuple[float, float, float] = None
    track_range: tuple[float, float] = None
    speed:       float     = None
    force:       float     = None

# Initialize CartCfg and assign class_type
CART_CFG = CartCfg(init_state = CartCfg.InitialStateCfg(
                                pos=(0.0,0.0,0.0),
                                rot=(0.0,0.0,0.0,1.0))
               )
CART_CFG.size = 0.2  # Half‐extent of the box
CART_CFG.x = 1.8
CART_CFG.y = 0.1
CART_CFG.z_range = (1.4, 2.2)
CART_CFG.axis = (1.0, 0.0, 0.0)
CART_CFG.track_range = (0.0, 1.5)
CART_CFG.speed = -1.0
CART_CFG.force = 2000.0
