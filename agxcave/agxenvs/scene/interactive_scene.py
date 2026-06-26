from __future__ import annotations

from typing import Dict, TYPE_CHECKING
from dataclasses import fields, replace
import logging
import sys

import agx
import agxSDK
import agxOSG

from agxcave.agxenvs.scene.scene_decorator import SceneDecorator
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sensors import SensorCfg, Sensor
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterial
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialCfg
from agxcave.agxenvs.terrains import TerrainModelCfg, TerrainModel
from agxcave.agxenvs.scene.gravity_cfg import GravityFieldCfg
from agxcave.agxenvs.reset_relaxation import ResetRelaxationCfg, ResetRelaxationResult, ResetRelaxationStatus
from agxcave.agxenvs.utils.configclass import MISSING

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveSceneCfg

logger = logging.getLogger(__name__)


class InteractiveScene:
    def __init__(self, cfg: InteractiveSceneCfg, sim, app, root=None) -> None:
        """Initializes the scene with the provided configuration."""

        self.sim: agxSDK.Simulation = sim  # Global AGX simulation
        self.app = app
        self.root = root
        self.cfg: InteractiveSceneCfg = cfg

        self.scene_decorator: SceneDecorator | None = None
        self.assets: Dict[str, AssetBase] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.terrain: TerrainModel | None = None

        self.contact_materials: Dict[str, ContactMaterial] = {}
        self.contact_material_cfgs: Dict[str, ContactMaterialCfg] = {}

        logger.debug("Initializing InteractiveScene...")
        self._build_scene()

    def _build_scene(self):
        """Parse cfg and build the whole simulation."""
        if self.cfg.scene_decorator is not None:
            self.scene_decorator = SceneDecorator(self.cfg.scene_decorator)

        # other enteties
        self._add_entities_from_cfg()
        # When the terrain and the assets are in place we set up the contact materials
        self._handle_contact_materials()
        if hasattr(self.cfg, "target_position") and self.cfg.target_position is not None:
            # Create target frame visualization if configured
            self._create_target_frame_if_configured()

        logger.debug("Scene initialization complete.")

    def _add_entities_from_cfg(self):
        """Instantiate everything that appears in cfg."""
        for f in fields(self.cfg):  # <– hier statt vars(...)
            name = f.name
            value = getattr(self.cfg, name)

            if value in (None, MISSING):
                continue
            if isinstance(value, ResetRelaxationCfg):
                continue

            # -------- terrain -------------------------------------------------
            if isinstance(value, TerrainModelCfg):
                self.terrain = TerrainModel(value, self.root, self.sim)
                continue

            # -------- assets --------------------------------------------------
            if isinstance(value, AssetBaseCfg):
                asset_cls = value.class_type
                asset = asset_cls(value)
                self.assets[name] = asset
                continue

            # -------- sensors -------------------------------------------------
            if isinstance(value, SensorCfg):
                sensor_cls = value.class_type
                sensor = sensor_cls(value)
                self.sensors[name] = sensor
                continue

            # -------- contact materials -------------------------------------------------
            if isinstance(value, ContactMaterialCfg):
                self.contact_material_cfgs[name] = value
                continue

            # -------- gravity fields ----------------
            if isinstance(value, GravityFieldCfg):
                gravity_cls = value.class_type
                gravity_cls(value)
                continue

            logger.warning("skipping asset %r: %r", name, type(value))

    def _handle_contact_materials(self) -> None:
        if self.sim is None:
            raise RuntimeError("Cannot setup contact material without sim.")
        # Loop through configs and delegate to ContactMaterial class
        for name, cfg in self.contact_material_cfgs.items():
            handler = ContactMaterial(cfg, self.sim, self)
            handler.setup()
            handler.apply_parameters()
            self.contact_materials[name] = handler

    def update(self, context):
        if self.scene_decorator is not None:
            self.scene_decorator.on_context(context)

    def reset(self):
        """Reset the scene to its initial state."""
        if self.terrain:
            self.terrain.reset()

        logger.debug("Resetting InteractiveScene...")
        for asset in self.assets.values():
            reset_fn = getattr(asset, "reset", None)
            if callable(reset_fn):
                reset_fn()

        for sensor in self.sensors.values():
            reset_fn = getattr(sensor, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def post_reset_relaxation(self) -> ResetRelaxationResult:
        cfg = self.cfg.reset_relaxation
        self._reset_simulation_timestamp()
        if not cfg.enabled:
            return ResetRelaxationResult(steps=0, stable=True, reason="disabled")
        if cfg.max_steps < 0:
            raise ValueError("Reset relaxation max_steps must be non-negative.")
        if cfg.min_steps < 0:
            raise ValueError("Reset relaxation min_steps must be non-negative.")
        if cfg.stable_steps < 1:
            raise ValueError("Reset relaxation stable_steps must be at least 1.")
        if cfg.log_every_n_steps < 0:
            raise ValueError("Reset relaxation log_every_n_steps must be non-negative.")

        participants = self._reset_relaxation_participants()
        if not participants:
            return ResetRelaxationResult(steps=0, stable=True, reason="no_participants")

        steps = 0
        stable_count = 0
        statuses: tuple[ResetRelaxationStatus, ...] = ()
        finalize_errors: list[Exception] = []

        try:
            for _, _, _, prepare_fn, _ in participants:
                if prepare_fn is not None:
                    prepare_fn()

            while steps < cfg.max_steps:
                self.sim.stepForward()
                steps += 1
                statuses = tuple(replace(status_fn(), name=name) for name, _, status_fn, _, _ in participants)
                required_statuses = tuple(
                    status for status, (_, _, _, _, required) in zip(statuses, participants) if required
                )
                required_relaxed = all(status.relaxed for status in required_statuses)
                if steps < cfg.min_steps:
                    required_relaxed = False

                stable_count = stable_count + 1 if required_relaxed else 0
                scene_stable = stable_count >= cfg.stable_steps
                self._log_reset_relaxation_statuses(steps, statuses, scene_stable=scene_stable)
                if scene_stable:
                    return ResetRelaxationResult(steps=steps, stable=True, statuses=statuses, reason="stable")

            result = ResetRelaxationResult(steps=steps, stable=False, statuses=statuses, reason="max_steps")
            if cfg.fail_on_unstable:
                raise RuntimeError(self._format_reset_relaxation_failure(result))
            return result
        finally:
            for name, _, _, _, _ in reversed(participants):
                finalize_fn = getattr(self.assets[name], "finalize_reset_relaxation", None)
                if callable(finalize_fn):
                    try:
                        finalize_fn()
                    except Exception as exc:
                        finalize_errors.append(exc)
            self._reset_simulation_timestamp()
            if finalize_errors and sys.exc_info()[0] is None:
                raise RuntimeError("Reset relaxation finalization failed.") from finalize_errors[0]

    def _reset_relaxation_participants(self):
        participants = []
        for name, asset in self.assets.items():
            relaxed_cfg = getattr(getattr(asset, "cfg", None), "relaxed", None)
            relaxed_enabled = bool(getattr(relaxed_cfg, "enabled", False))
            required = bool(getattr(relaxed_cfg, "required", True))
            prepare_fn = getattr(asset, "prepare_reset_relaxation", None)
            finalize_fn = getattr(asset, "finalize_reset_relaxation", None)
            status_fn = getattr(asset, "reset_relaxation_status", None)
            has_lifecycle_hook = callable(prepare_fn) or callable(finalize_fn)
            has_custom_status = callable(status_fn) and "reset_relaxation_status" in type(asset).__dict__

            if not relaxed_enabled and not has_lifecycle_hook and not has_custom_status:
                continue
            if has_lifecycle_hook and not relaxed_enabled and not has_custom_status:
                raise RuntimeError(
                    f"Asset '{name}' defines reset relaxation lifecycle hooks but no enabled RelaxedCfg "
                    "or asset-specific reset_relaxation_status()."
                )
            if not callable(status_fn):
                raise RuntimeError(f"Asset '{name}' participates in reset relaxation but has no status hook.")

            participants.append((name, asset, status_fn, prepare_fn if callable(prepare_fn) else None, required))
        return participants

    def _format_reset_relaxation_failure(self, result: ResetRelaxationResult) -> str:
        required = []
        optional = []
        for status in result.statuses:
            relaxed_cfg = getattr(getattr(self.assets.get(status.name), "cfg", None), "relaxed", None)
            target = required if bool(getattr(relaxed_cfg, "required", True)) else optional
            target.append(status)

        failing = [status for status in required if not status.relaxed]
        details = "; ".join(self._format_reset_relaxation_status(status) for status in failing)
        return (
            f"Reset relaxation failed for scene {type(self.cfg).__name__} after {result.steps} steps. "
            f"Required participants={len(required)}, failing={len(failing)}. "
            f"Optional participants={len(optional)}. {details}"
        )

    @staticmethod
    def _format_reset_relaxation_status(status: ResetRelaxationStatus) -> str:
        metrics = ""
        if status.metrics:
            metric_parts = [f"{key}={value:.6g}" for key, value in sorted(status.metrics.items())]
            metrics = f" metrics=({', '.join(metric_parts)})"
        reason = f" reason={status.reason}" if status.reason else ""
        return f"{status.name}: relaxed={status.relaxed}{reason}{metrics}"

    def _reset_simulation_timestamp(self) -> None:
        self.sim.setTimeStamp(0.0)  # type: ignore

    def _log_reset_relaxation_statuses(
        self,
        steps: int,
        statuses: tuple[ResetRelaxationStatus, ...],
        *,
        scene_stable: bool = False,
    ) -> None:
        every_n_steps = self.cfg.reset_relaxation.log_every_n_steps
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

    def get_asset(self, name: str) -> AssetBase | None:
        """Return any asset by name."""
        return self.assets.get(name, None)

    def _create_target_frame_if_configured(self):
        """Create target frame visualization if target_position is configured"""
        # Create observer frame with just a name (simplest approach)
        self.target_frame = agx.ObserverFrame("target_frame")

        # Set position using transform
        transform = agx.AffineMatrix4x4()
        transform.setTranslate(agx.Vec3(*self.cfg.target_position))
        self.target_frame.setTransform(transform)

        # Add to simulation
        self.sim.add(self.target_frame)
        # Create visual representation with coordinate axes
        agxOSG.createVisual(self.target_frame, self.root, 0.8)

    def get_target_frame(self):
        return self.target_frame
