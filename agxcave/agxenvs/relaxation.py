from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, replace
from typing import Any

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


def run_reset_relaxation(
    sim,
    participants: list[tuple[str, Any, bool]],
    cfg: ResetRelaxationCfg,
    *,
    scene_type_name: str = "",
) -> ResetRelaxationResult:
    """Run the scene-owned reset relaxation loop.

    Parameters
    ----------
    sim:
        AGX simulation; must expose ``stepForward()`` and ``setTimeStamp(float)``.
    participants:
        Sequence of ``(name, asset, required)`` tuples collected by the scene.
    cfg:
        Scene-level relaxation configuration.
    scene_type_name:
        Name of the scene config class; used in failure messages.
    """
    sim.setTimeStamp(0.0)
    if not cfg.enabled:
        return ResetRelaxationResult(steps=0, stable=True, reason="disabled")
    if not participants:
        return ResetRelaxationResult(steps=0, stable=True, reason="no_participants")

    steps = 0
    stable_count = 0
    statuses: tuple[ResetRelaxationStatus, ...] = ()
    finalize_errors: list[Exception] = []

    try:
        for _, asset, _ in participants:
            asset.prepare_reset_relaxation()

        while steps < cfg.max_steps:
            sim.stepForward()
            steps += 1
            statuses = tuple(replace(asset.reset_relaxation_status(), name=name) for name, asset, _ in participants)
            required_statuses = tuple(status for status, (_, _, required) in zip(statuses, participants) if required)
            required_assets_stable = all(status.relaxed for status in required_statuses)
            stable_count = stable_count + 1 if required_assets_stable else 0
            scene_stable = stable_count >= cfg.stable_steps
            _log_statuses(steps, statuses, cfg=cfg, scene_stable=scene_stable)
            if scene_stable:
                return ResetRelaxationResult(steps=steps, stable=True, statuses=statuses, reason="stable")

        result = ResetRelaxationResult(steps=steps, stable=False, statuses=statuses, reason="max_steps")
        if cfg.fail_on_unstable:
            required_map = {name: required for name, _, required in participants}
            raise RuntimeError(_format_failure(result, required_map, scene_type_name))
        return result
    finally:
        for _, asset, _ in reversed(participants):
            try:
                asset.finalize_reset_relaxation()
            except Exception as exc:
                finalize_errors.append(exc)
        sim.setTimeStamp(0.0)
        if finalize_errors and sys.exc_info()[0] is None:
            raise RuntimeError("Reset relaxation finalization failed.") from finalize_errors[0]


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
