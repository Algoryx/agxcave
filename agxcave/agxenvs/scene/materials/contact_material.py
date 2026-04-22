from __future__ import annotations
from typing import TYPE_CHECKING

import agx
import agxSDK

from agxcave.agxenvs.assets.asset_base import AssetBase

from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    ContactMaterialCfg,
    AssetMaterialRef,
    TerrainMaterialRef,
)
from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.interactive_scene import InteractiveScene

class ContactMaterial:
    """
    Creates/configures a contact material between two entities.
    """

    def __init__(
        self,
        cfg: ContactMaterialCfg,
        sim: agxSDK.Simulation,
        scene: InteractiveScene,
    ):
        self.cfg = cfg
        self.sim = sim
        self.scene = scene
        self.mgr = sim.getMaterialManager()
        self.factories = {
            "configure": self.mgr.getContactMaterial,
            "create": self.mgr.getOrCreateContactMaterial,
        }
        self.cm: agx.ContactMaterial | None = None

    def _prepare_entity(
        self,
        entity_ref: AssetMaterialRef | TerrainMaterialRef,
    ) -> agx.Material:
        """
        Resolve a material reference and return the material.
        """

        if isinstance(entity_ref, AssetMaterialRef):
            asset = self.scene.get_asset(entity_ref.asset_name)
            if not isinstance(asset, AssetBase):
                raise TypeError(
                    f"Asset {entity_ref.asset_name!r}: {asset} is not an Asset"
                )
            return asset.get_material(entity_ref.asset_attribute)

        if isinstance(entity_ref, TerrainMaterialRef):
            if self.scene.terrain is None:
                raise RuntimeError("Cannot get terrain material before generation")
            return self.scene.terrain.get_material(entity_ref.variant)

        raise TypeError(
            f"Unsupported material-ref type {type(entity_ref).__name__!r}; "
            "expected AssetMaterialRef or TerrainMaterialRef"
        )

    def setup(self) -> None:
        """
        Create or get the contact material and set up friction models.
        """
        mat1 = self._prepare_entity(self.cfg.entity1)
        mat2 = self._prepare_entity(self.cfg.entity2)

        factory = self.factories[self.cfg.mode]
        cm = factory(mat1, mat2)
        if cm is None:
            raise RuntimeError(
                f"No existing contact material between {mat1.getName()} and {mat2.getName()}"
            )

        if self.cfg.friction_model is not None:
            set_friction_model(cm, self.cfg.friction_model, self.scene)

        self.cm = cm

    def update_parameters(self, cfg: ContactMaterialParametersCfg) -> None:
        self.cfg.parameters = cfg
        self.apply_parameters()

    def apply_parameters(self) -> None:
        if self.cm is None:
            raise RuntimeError("ContactMaterial.setup() must be called first")
        cfg: ContactMaterialParametersCfg = self.cfg.parameters
        set_material_parameters_from_cfg(cfg, self.cm)


def set_friction_model(
    cm: agx.ContactMaterial,
    fm_cfg: FrictionModelCfg,
    scene: InteractiveScene,
) -> None:
    if fm_cfg.factory is not None:
        cm.setFrictionModel(fm_cfg.factory(scene, **fm_cfg.params))
        return

    model = fm_cfg.model(fm_cfg.solve)
    cm.setFrictionModel(model)
