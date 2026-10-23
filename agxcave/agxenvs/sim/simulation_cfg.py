# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import dataclass


@dataclass
class SimulationCfg:
    """Configuration handed to SimulationContext via ManagerBasedEnv."""

    dt: float = 1.0 / 60.0

    # headless: no visible window/screen
    headless: bool = False

    # sim-steps between draws, 0 means never
    render_interval: int = 1

    num_threads: int | None = None
