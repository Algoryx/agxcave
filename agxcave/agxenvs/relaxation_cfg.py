from __future__ import annotations

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass


@configclass
class ResetRelaxationCfg(ConfigBase):
    """Configures scene-owned reset relaxation"""

    enabled: bool = True
    """
    Whether the scene runs reset relaxation.

    If disabled, relaxation returns immediately with zero steps and no
    simulation stepping.
    """
    max_steps: int = 5
    """
    Maximum number of simulation steps allowed for relaxation.
    5 steps by default to encourage fast relaxation.

    This is an upper bound only when at least one asset or terrain participates.
    If no entities participate, relaxation returns immediately with zero steps and
    reason ``"no_participants"``.
    """
    stable_steps: int = 2
    """
    Number of consecutive stable steps required before relaxation succeeds.
    """
    fail_on_unstable: bool = True
    """
    Whether to raise an error when ``max_steps`` is reached before stability.
    """
    log_every_n_steps: int = 0
    """
    Interval for logging per-participant relaxation status.

    A value of ``0`` disables periodic logging. When positive, the stable step
    is always logged even if it does not fall on the interval.
    """
    render_relaxation: bool = False
    """
    Whether to draw OSG graphics for each relaxation step instead of stepping
    headlessly.

    Requires a graphics context: ``SimulationCfg.headless`` and
    ``SimulationCfg.render_interval`` must not both disable it (see
    ``ManagerBasedEnvCfg.validate``).
    """

    def __post_init__(self):
        if self.max_steps < 0:
            raise ValueError("Reset relaxation max_steps must be non-negative.")
        if self.stable_steps < 1:
            raise ValueError("Reset relaxation stable_steps must be at least 1.")
        if self.log_every_n_steps < 0:
            raise ValueError("Reset relaxation log_every_n_steps must be non-negative.")


@configclass
class RelaxedBodyCfg(ConfigBase):
    body: str = MISSING
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 0.05


@configclass
class RelaxationCfg(ConfigBase):
    """Configures asset participation in scene-owned reset relaxation."""

    enabled: bool = True
    """
    Whether this asset participates in scene-owned reset relaxation.
    """
    bodies: tuple[RelaxedBodyCfg, ...] = ()
    """
    Bodies used for default velocity-based relaxation status.

    If empty, the asset chooses an asset-local default: rigid bodies evaluate
    themselves, articulations evaluate their configured ``reference_body_name``,
    and rigid body collections evaluate every body using its collection key.
    """
    required: bool = True
    """
    Whether this asset must be relaxed before the scene can accept the reset.
    """


DISABLED_RELAXATION_CFG = RelaxationCfg(enabled=False)
