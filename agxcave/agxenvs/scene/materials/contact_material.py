from typing import Callable

import agx
import agxSDK

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.terrains import TerrainModel

from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    ContactMaterialCfg,
    AssetMaterialRef,
    TerrainMaterialRef,
)
from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg

class ContactMaterial:
    """
    Creates/configures a contact material between two entities.
    """

    def __init__(
        self,
        cfg: ContactMaterialCfg,
        sim: agxSDK.Simulation,
        terrain: TerrainModel | None,
        get_asset: Callable[[str], object],
    ):
        if not sim:
            raise RuntimeError("Cannot setup contact materials without sim")
        self.cfg = cfg
        self.sim = sim
        self.terrain = terrain
        self.get_asset = get_asset
        self.mgr = sim.getMaterialManager()
        self.factories = {
            "configure": self.mgr.getContactMaterial,
            "create": self.mgr.getOrCreateContactMaterial,
        }
        self.cm: agx.ContactMaterial | None = None

    def _prepare_entity(
        self,
        entity_ref: AssetMaterialRef | TerrainMaterialRef,
    ) -> tuple[AssetBase | None, agx.Material]:
        """
        Resolve a material reference and return the owning asset and material.
        """

        if isinstance(entity_ref, AssetMaterialRef):
            asset = self.get_asset(entity_ref.asset_name)
            if not isinstance(asset, AssetBase):
                raise TypeError(
                    f"Asset {entity_ref.asset_name!r}: {asset} is not an Asset"
                )
            return asset, asset.get_material(entity_ref.asset_attribute)

        if isinstance(entity_ref, TerrainMaterialRef):
            if self.terrain is None:
                raise RuntimeError("Cannot get terrain material before generation")
            return None, self.terrain.get_material(entity_ref.variant)

        raise TypeError(
            f"Unsupported material-ref type {type(entity_ref).__name__!r}; "
            "expected AssetMaterialRef or TerrainMaterialRef"
        )

    def setup(self) -> None:
        """
        Create or get the contact material and set up friction models.
        """
        asset1, mat1 = self._prepare_entity(self.cfg.entity1)
        _, mat2 = self._prepare_entity(self.cfg.entity2)

        factory = self.factories.get(self.cfg.mode)
        if factory is None:
            valid = ", ".join(f"'{mode}'" for mode in self.factories)
            raise ValueError(
                f"Invalid contact material mode {self.cfg.mode!r}; expected one of {valid}"
            )

        cm = factory(mat1, mat2)
        if cm is None:
            raise RuntimeError(
                f"No existing contact material between {mat1.getName()} and {mat2.getName()}"
            )

        if self.cfg.friction_model is not None:
            set_friction_model(cm, self.cfg.friction_model, asset1)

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
    asset: AssetBase | None,
) -> None:
    if fm_cfg.custom is not None:
        assert asset is not None
        fm_cfg.custom(asset, cm)
        return

    model = fm_cfg.model(fm_cfg.solve)
    cm.setFrictionModel(model)
