# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import dataclass
from typing import Literal


@dataclass
class SimulationCfg:
    """Configuration handed to SimulationContext via ManagerBasedEnv."""

    dt: float = 1.0 / 60.0

    # How to render.
    # None: no per-step rendering
    # 'human': render to a window or offscreen graphics context
    # 'rgb_array': render to array (not implemented)
    render_mode: Literal["human", "rgb_array"] | None = "human"

    # headless: no visible window/screen
    headless: bool = False

    # enable_graphics: whether AGX graphics infrastructure should be initialized at all.
    # This should stay True for camera/sensor-based tasks even in headless mode.
    enable_graphics: bool = True

    # sim-steps between draws
    render_interval: int = 1
