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

    num_threads: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.num_threads, bool) or not isinstance(self.num_threads, int) or self.num_threads < 1:
            raise ValueError("Simulation num_threads must be a positive integer.")
