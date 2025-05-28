# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import dataclass
from enum import IntEnum

class RenderMode(IntEnum):
    HEADLESS = 0          # no graphics
    PARTIAL  = 1          # window only when env asks
    FULL     = 2          # draw every sim-step


@dataclass
class SimulationCfg:
    """Configuration handed to SimulationContext via ManagerBasedEnv."""
    dt: float = 1.0 / 120.0
    render_mode: str | RenderMode | None = None   # "human", "rgb_array", None
    headless: bool = False
    render_interval: int = 1                      # sim-steps between draws
