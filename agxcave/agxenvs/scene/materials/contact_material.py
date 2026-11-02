from __future__ import annotations
from typing import TYPE_CHECKING

import agx

from agxcave.agxenvs.assets.asset_base import AssetBase

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.interactive_scene import InteractiveScene
    from agxcave.agxenvs.scene.materials.contact_material_cfg import (
        ContactMaterialParametersCfg,
        ContactMaterialCfg,
        AssetMaterialRef,
        TerrainMaterialRef,
    )


class ContactMaterial:
    """
    Creates and fully configures a contact material between existing scene entities.
    """

    def __init__(
        self,
        cfg: ContactMaterialCfg,
        scene: InteractiveScene,
    ) -> None:
        self.cfg = cfg
        self._contact_material = self._create_contact_material(scene)
        self._set_friction_model(scene)
        self._apply_parameters(cfg.parameters)

    @property
    def contact_material(self) -> agx.ContactMaterial:
        """Underlying mutable AGX material; the handle cannot be reassigned."""
        return self._contact_material

    def update_parameters(self, parameters: ContactMaterialParametersCfg) -> None:
        """Apply supplied settings, preserving AGX values for fields set to None.

        The config records the latest supplied settings, not a complete snapshot
        of the AGX material. If application fails, the config is unchanged, but
        AGX setters that already succeeded are not rolled back.
        """
        self._apply_parameters(parameters)
        self.cfg.parameters = parameters

    def _resolve_material(
        self,
        entity_ref: AssetMaterialRef | TerrainMaterialRef,
        scene: InteractiveScene,
    ) -> agx.Material:
        """
        Resolve a material reference and return the material.
        """
        # Imported here because the configuration supplies this class as its default.
        from .contact_material_cfg import AssetMaterialRef

        if isinstance(entity_ref, AssetMaterialRef):
            asset = scene.get_asset(entity_ref.asset_name)
            if not isinstance(asset, AssetBase):
                raise TypeError(f"Asset {entity_ref.asset_name!r}: {asset} is not an Asset")
            return asset.get_material(entity_ref.material_name)

        if scene.terrain is None:
            raise RuntimeError("Cannot get terrain material before generation")
        return scene.terrain.get_material(entity_ref.variant)

    def _create_contact_material(self, scene: InteractiveScene) -> agx.ContactMaterial:
        """
        Resolve the material pair and create or retrieve its contact material.
        """
        material_manager = scene.sim.getMaterialManager()
        material1 = self._resolve_material(self.cfg.entity1, scene)
        material2 = self._resolve_material(self.cfg.entity2, scene)

        if self.cfg.mode == "configure":
            contact_material = material_manager.getContactMaterial(material1, material2)
        elif self.cfg.mode == "create":
            contact_material = material_manager.getOrCreateContactMaterial(material1, material2)
        else:
            raise ValueError(f"Unsupported contact material mode: {self.cfg.mode!r}")
        if contact_material is None:
            raise RuntimeError(f"No existing contact material between {material1.getName()} and {material2.getName()}")

        return contact_material

    def _apply_parameters(self, parameters: ContactMaterialParametersCfg) -> None:
        from .material import set_material_parameters_from_cfg

        set_material_parameters_from_cfg(parameters, self._contact_material)

    def _set_friction_model(self, scene: InteractiveScene) -> None:
        friction_cfg = self.cfg.friction_model
        if friction_cfg is None:
            return
        if friction_cfg.factory is not None:
            model = friction_cfg.factory(scene, **friction_cfg.params)
        else:
            model = friction_cfg.model(friction_cfg.solve)

        self._contact_material.setFrictionModel(model)
