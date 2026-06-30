from __future__ import annotations

from dataclasses import dataclass

from agxcave.agxenvs.utils.configclass import MISSING, configclass


@configclass
class ResetRelaxationCfg:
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

    This is an upper bound only when at least one asset participates. If no
    assets participate, relaxation returns immediately with zero steps and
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
    Interval for logging per-asset relaxation status.

    A value of ``0`` disables periodic logging. When positive, the stable step
    is always logged even if it does not fall on the interval.
    """

    def __post_init__(self):
        if self.max_steps < 0:
            raise ValueError("Reset relaxation max_steps must be non-negative.")
        if self.stable_steps < 1:
            raise ValueError("Reset relaxation stable_steps must be at least 1.")
        if self.log_every_n_steps < 0:
            raise ValueError("Reset relaxation log_every_n_steps must be non-negative.")


@configclass
class RelaxedBodyCfg:
    body: str = MISSING
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 0.05


@configclass
class RelaxationCfg:
    """Configures asset participation in scene-owned reset relaxation."""

    enabled: bool = True
    """
    Whether this asset participates in scene-owned reset relaxation.
    """
    bodies: tuple[RelaxedBodyCfg, ...] = ()
    """
    Bodies used for default velocity-based relaxation status.

    If empty, the asset chooses an asset-local default: rigid bodies evaluate
    themselves, while articulations evaluate their configured ``reference_body_name``.
    """
    required: bool = True
    """
    Whether this asset must be relaxed before the scene can accept the reset.
    """


@dataclass(frozen=True)
class ResetRelaxationStatus:
    relaxed: bool
    name: str
    reason: str | None = None
    metrics: dict[str, float] | None = None


@dataclass(frozen=True)
class ResetRelaxationResult:
    steps: int
    stable: bool
    statuses: tuple[ResetRelaxationStatus, ...] = ()
    reason: str | None = None


DISABLED_RELAXATION_CFG = RelaxationCfg(enabled=False)


def velocity_status_for_bodies(
    *,
    name: str,
    body_cfgs: tuple[RelaxedBodyCfg, ...],
    body_getter,
) -> ResetRelaxationStatus:
    metrics: dict[str, float] = {}
    failing: list[str] = []

    for body_cfg in body_cfgs:
        body = body_getter(body_cfg.body)
        linear_velocity = float(body.getVelocity().length())
        angular_velocity = float(body.getAngularVelocity().length())
        linear_key = f"{body_cfg.body}.linear_velocity"
        angular_key = f"{body_cfg.body}.angular_velocity"
        metrics[linear_key] = linear_velocity
        metrics[angular_key] = angular_velocity

        if linear_velocity > body_cfg.max_linear_velocity:
            failing.append(linear_key)
        if angular_velocity > body_cfg.max_angular_velocity:
            failing.append(angular_key)

    return ResetRelaxationStatus(
        relaxed=not failing,
        name=name,
        reason=None if not failing else f"velocity thresholds exceeded: {', '.join(failing)}",
        metrics=metrics,
    )
