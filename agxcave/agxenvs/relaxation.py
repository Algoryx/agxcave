from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import agx

from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg, ResetRelaxationCfg

logger = logging.getLogger(__name__)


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


class ResetRelaxationTarget(Protocol):
    """Lifecycle contract shared by assets and optional terrain participants."""

    def prepare_reset_relaxation(self) -> None: ...
    def reset_relaxation_status(self) -> ResetRelaxationStatus: ...
    def finalize_reset_relaxation(self) -> None: ...


ResetRelaxationParticipant = tuple[str, ResetRelaxationTarget, bool]


def velocity_status_for_bodies(
    *,
    name: str,
    body_cfgs: tuple[RelaxedBodyCfg, ...],
    bodies: tuple[agx.RigidBody, ...],
) -> ResetRelaxationStatus:
    if len(body_cfgs) != len(bodies):
        raise ValueError("Relaxation body configs and bodies must have the same length.")

    metrics: dict[str, float] = {}
    failing: list[str] = []

    for body_cfg, body in zip(body_cfgs, bodies):
        linear_velocity = body.getVelocity().length()
        angular_velocity = body.getAngularVelocity().length()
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


class ResetRelaxation:
    """Tracks scene-owned reset relaxation between scene simulation steps.

    The caller handles simulation and stepping. This class owns
    relaxation-specific lifecycle hooks, status collection, stability tracking,
    logging, failure formatting, and finalization.
    """

    def __init__(
        self,
        participants: list[ResetRelaxationParticipant],
        cfg: ResetRelaxationCfg,
        *,
        scene_type_name: str = "",
    ) -> None:
        self.participants = participants
        self.cfg = cfg
        self.scene_type_name = scene_type_name
        self.steps = 0
        self.stable_count = 0
        self.statuses: tuple[ResetRelaxationStatus, ...] = ()
        self.result: ResetRelaxationResult | None = None
        self._should_finalize = False

    def __enter__(self):
        if not self.cfg.enabled:
            self.result = ResetRelaxationResult(steps=0, stable=True, reason="disabled")
            return self
        if not self.participants:
            self.result = ResetRelaxationResult(steps=0, stable=True, reason="no_participants")
            return self

        self._should_finalize = True
        try:
            for _, asset, _ in self.participants:
                asset.prepare_reset_relaxation()
        except Exception:
            self._finalize(exc_type=Exception)
            raise
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        self._finalize(exc_type=exc_type)
        return False

    def _finalize(self, exc_type) -> None:
        finalize_errors: list[Exception] = []
        if self._should_finalize:
            for _, asset, _ in reversed(self.participants):
                try:
                    asset.finalize_reset_relaxation()
                except Exception as exc:
                    finalize_errors.append(exc)
            self._should_finalize = False

        if finalize_errors and exc_type is None:
            raise RuntimeError("Reset relaxation finalization failed.") from finalize_errors[0]

    @property
    def done(self) -> bool:
        return self.result is not None or self.steps >= self.cfg.max_steps

    def collect_relaxation_result(self) -> ResetRelaxationResult | None:
        if self.result is not None:
            return self.result
        if self.steps >= self.cfg.max_steps:
            raise RuntimeError("Cannot update reset relaxation after max_steps has been reached.")

        self.steps += 1
        self.statuses = tuple(
            replace(asset.reset_relaxation_status(), name=name) for name, asset, _ in self.participants
        )
        required_statuses = tuple(
            status for status, (_, _, required) in zip(self.statuses, self.participants) if required
        )
        required_assets_stable = all(status.relaxed for status in required_statuses)
        self.stable_count = self.stable_count + 1 if required_assets_stable else 0
        scene_stable = self.stable_count >= self.cfg.stable_steps
        _log_statuses(self.steps, self.statuses, cfg=self.cfg, scene_stable=scene_stable)
        if scene_stable:
            self.result = ResetRelaxationResult(
                steps=self.steps,
                stable=True,
                statuses=self.statuses,
                reason="stable",
            )
        return self.result

    def max_steps_result(self) -> ResetRelaxationResult:
        if self.result is not None:
            return self.result

        self.result = ResetRelaxationResult(
            steps=self.steps,
            stable=False,
            statuses=self.statuses,
            reason="max_steps",
        )
        if self.cfg.fail_on_unstable:
            required_map = {name: required for name, _, required in self.participants}
            raise RuntimeError(_format_failure(self.result, required_map, self.scene_type_name))
        return self.result


def _format_failure(
    result: ResetRelaxationResult,
    required_map: dict[str, bool],
    scene_type_name: str,
) -> str:
    required = []
    optional = []
    for status in result.statuses:
        target = required if required_map.get(status.name, True) else optional
        target.append(status)
    failing = [status for status in required if not status.relaxed]
    details = "; ".join(_format_status(status) for status in failing)
    return (
        f"Reset relaxation failed for scene {scene_type_name} after {result.steps} steps. "
        f"Required participants={len(required)}, failing={len(failing)}. "
        f"Optional participants={len(optional)}. {details}"
    )


def _format_status(status: ResetRelaxationStatus) -> str:
    metrics = ""
    if status.metrics:
        metric_parts = [f"{key}={value:.6g}" for key, value in sorted(status.metrics.items())]
        metrics = f" metrics=({', '.join(metric_parts)})"
    reason = f" reason={status.reason}" if status.reason else ""
    return f"{status.name}: relaxed={status.relaxed}{reason}{metrics}"


def _log_statuses(
    steps: int,
    statuses: tuple[ResetRelaxationStatus, ...],
    *,
    cfg: ResetRelaxationCfg,
    scene_stable: bool = False,
) -> None:
    every_n_steps = cfg.log_every_n_steps
    if not every_n_steps or (not scene_stable and steps % every_n_steps != 0):
        return
    for status in statuses:
        logger.info(
            "reset relaxation step=%s scene_stable=%s asset=%s relaxed=%s reason=%s metrics=%s",
            steps,
            scene_stable,
            status.name,
            status.relaxed,
            status.reason,
            status.metrics,
        )
