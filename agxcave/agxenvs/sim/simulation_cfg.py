# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import dataclass
from typing import Literal


@dataclass
class SimulationCfg:
    """Configuration handed to SimulationContext via ManagerBasedEnv."""

    dt: float = 1.0 / 60.0

    # How to render. Only kept for compatibility with Gym
    # 'human': render to a window (if there is one)
    # 'rgb_array': render to array (not implemented)
    render_mode: Literal["human"] = "human"

    # headless: Should there not be a window
    headless: bool = False

    # sim-steps between draws
    render_interval: int = 1
