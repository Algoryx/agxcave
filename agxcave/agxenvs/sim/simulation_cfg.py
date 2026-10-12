# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import dataclass


@dataclass
class SolverCfg:
    """Optional AGX solver overrides; None preserves the engine default."""

    force_iterative: bool | None = None
    resting_iterations: int | None = None
    impact_iterations: int | None = None
    dry_friction_iterations: int | None = None

    def __post_init__(self):
        for count in (self.resting_iterations, self.impact_iterations, self.dry_friction_iterations):
            if count is not None and count < 0:
                raise ValueError("Solver iteration counts must be non-negative.")


@dataclass
class SimulationCfg:
    """Configuration handed to SimulationContext via ManagerBasedEnv."""

    dt: float = 1.0 / 60.0

    # headless: no visible window/screen
    headless: bool = False

    # sim-steps between draws, 0 means never
    render_interval: int = 1

    solver: SolverCfg | None = None
