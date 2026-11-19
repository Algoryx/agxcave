import math

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class SimulationCfg(ConfigBase):
    """Configuration handed to SimulationContext via ManagerBasedEnv."""

    dt: float = 1.0 / 60.0
    """Simulation timestep in seconds; must be finite and positive."""

    headless: bool = False
    """Run without a visible window."""

    render_interval: int = 1
    """Simulation steps between draws; zero disables rendering. Must be nonnegative."""

    num_threads: int = 1
    """Number of AGX threads; must be at least one."""

    def validate(self) -> None:
        if self.num_threads < 1:
            raise ValueError("Simulation num_threads must be at least 1.")
        if self.render_interval < 0:
            raise ValueError("Simulation render_interval must be nonnegative.")
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Simulation dt must be finite and positive.")
