from __future__ import annotations

from typing import TYPE_CHECKING

import agx

from agxcave.agxenvs.assets.asset_base import AssetBase

if TYPE_CHECKING:
    from .asset_collection_cfg import AssetCollectionCfg


class AssetCollection(AssetBase):
    """Collection of assets spawned as a single scene entity."""

    def __init__(self, cfg: AssetCollectionCfg):
        self.assets: dict[str, AssetBase] = {}
        self.bodies: dict[str, agx.RigidBody] = {}
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        self.assets = {}
        self.bodies = {}

        for name, asset_cfg in self.cfg.assets.items():
            cfg = asset_cfg.copy()
            if cfg.name is None:
                cfg.name = name
            asset = cfg.class_type(cfg)
            self.assets[name] = asset

            body = getattr(asset, "body", None)
            if isinstance(body, agx.RigidBody):
                self.bodies[name] = body

    def _create_visual(self) -> None:
        # Visuals are created by each child asset.
        pass

    def get_material(self, ref: str | None = None) -> agx.Material:
        if ref is None:
            if len(self.assets) == 1:
                return next(iter(self.assets.values())).get_material()
            raise ValueError("AssetCollection.get_material requires a ref when multiple assets exist.")

        asset = self.assets.get(ref)
        if asset is None:
            valid = ", ".join(self.assets.keys())
            raise KeyError(f"Unknown asset ref {ref!r}. Valid refs: {valid}")
        return asset.get_material()

    def reset(self) -> None:
        for asset in self.assets.values():
            reset_fn = getattr(asset, "reset", None)
            if callable(reset_fn):
                reset_fn()
