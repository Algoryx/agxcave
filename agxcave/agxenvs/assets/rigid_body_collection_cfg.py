from __future__ import annotations

from dataclasses import MISSING, _MISSING_TYPE

from agxcave.agxenvs.utils.configclass import configclass

from .asset_cfg import AssetBaseCfg
from .rigid_body_cfg import RigidBodyCfg
from .rigid_body_collection import RigidBodyCollection


@configclass
class RigidBodyCollectionCfg(AssetBaseCfg):
    """Config for a collection of rigid bodies."""

    class_type: type[RigidBodyCollection] = RigidBodyCollection
    rigid_bodies: dict[str, RigidBodyCfg] = {}
