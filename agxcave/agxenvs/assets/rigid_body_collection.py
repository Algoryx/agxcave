from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Iterator, override

import agx
import agxSDK

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.relaxation import ResetRelaxationStatus, velocity_status_for_bodies
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack

if TYPE_CHECKING:
    import agxSensor

    from .rigid_body import RigidBody
    from .rigid_body_cfg import RigidBodyCfg
    from .rigid_body_collection_cfg import RigidBodyCollectionCfg

logger = logging.getLogger(__name__)


class RigidBodyCollection(AssetBase):
    """Collection of rigid bodies spawned as a single asset."""

    cfg: RigidBodyCollectionCfg

    def __init__(self, cfg: RigidBodyCollectionCfg):
        self.assets: dict[str, RigidBody] = {}
        self.bodies: dict[str, agx.RigidBody] = {}
        self._assembly = agxSDK.Assembly()
        # Keep rollback active until subclasses have finished initializing the collection.
        with CleanupStack() as cleanup:
            self._cleanup = cleanup
            super().__init__(cfg)
            self._cleanup = cleanup.pop_all()

    @override
    def _initialize_impl(self) -> None:
        # Child bodies enter the simulation before the assembly itself is added.
        self._cleanup.callback(self.sim.remove, self._assembly)
        for name, cfg in self._iter_body_cfgs():
            asset = self._create_asset(cfg)
            self._cleanup.callback(asset.close)
            self.assets[name] = asset
            self.bodies[name] = asset.body
            self._assembly.add(asset.body)

        self.sim.add(self._assembly)

    @override
    def close(self) -> None:
        self._cleanup.close()

    def _iter_body_cfgs(self) -> Iterator[tuple[str, RigidBodyCfg]]:
        """Yield each collection key and an independent configuration for its body."""
        for name, body_cfg in self.cfg.rigid_bodies.items():
            cfg = body_cfg.copy()
            if cfg.name is None:
                cfg.name = name
            yield name, cfg

    def _create_asset(self, cfg: RigidBodyCfg) -> RigidBody:
        """Construct one configured child asset. Subclasses may provide runtime context."""
        return cfg.class_type(cfg)

    @override
    def _create_visual(self) -> None:
        # Visuals are created by each rigid body asset itself.
        pass

    @override
    def add_to_sensor_environment(self, environment: agxSensor.Environment) -> None:
        for asset in self.assets.values():
            asset.add_to_sensor_environment(environment)

    @override
    def get_material(self, name: str) -> agx.Material:
        for asset in self.assets.values():
            try:
                return asset.get_material(name)
            except KeyError:
                pass

        raise KeyError(name)

    @override
    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        """Check selected bodies, or every body in the collection by default."""
        body_cfgs = self.cfg.relaxation.bodies or tuple(RelaxedBodyCfg(body=name) for name in self.bodies)
        return velocity_status_for_bodies(
            name=self.cfg.name or type(self).__name__,
            body_cfgs=body_cfgs,
            bodies=tuple(self.bodies[body_cfg.body] for body_cfg in body_cfgs),
        )

    @override
    def reset(self) -> None:
        for asset in self.assets.values():
            reset_fn = getattr(asset, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._assembly.setPosition(agx.Vec3(*self.cfg.init_state.pos))
        self._assembly.setRotation(agx.Quat(*self.cfg.init_state.rot))
