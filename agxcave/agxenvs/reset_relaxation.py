from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from agxcave.agxenvs.utils.configclass import MISSING, configclass


@configclass
class ResetRelaxationCfg:
    enabled: bool = True
    max_steps: int = 120
    """
    Maximum number of steps before failing
    """
    stable_steps: int = 3
    """
    Number of steps scene must be stable before being relaxed
    """
    min_steps: int = 0
    """
    Minimum number of steps that must be taken regardless of whether scene is stable or not
    """
    fail_on_unstable: bool = True
    log_every_n_steps: int = 0


@configclass
class RelaxedBodyCfg:
    body: str = MISSING
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 0.05


@configclass
class RelaxedCfg:
    enabled: bool = True
    bodies: tuple[RelaxedBodyCfg, ...] = ()
    required: bool = True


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


DISABLED_RELAXED_CFG = RelaxedCfg(enabled=False)


def vector_length(vector: Any) -> float:
    """Return the magnitude of an AGX vector or a vector-like test double."""
    length = getattr(vector, "length", None)
    if callable(length):
        return float(length())

    components = []
    for attr in ("x", "y", "z"):
        value = getattr(vector, attr, None)
        if callable(value):
            value = value()
        if value is not None:
            components.append(float(value))

    if not components:
        components = [float(v) for v in vector]

    return math.sqrt(sum(component * component for component in components))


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
        linear_velocity = vector_length(body.getVelocity())
        angular_velocity = vector_length(body.getAngularVelocity())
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
