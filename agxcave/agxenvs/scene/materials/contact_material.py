# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Callable, Optional, Tuple

import agx
import agxSDK

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.terrains import TerrainModel

from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    ContactMaterialCfg,
    TerrainMaterialRef,
    ArticulationMaterialRef,
    RigidObjectMaterialRef,
)
from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg
from agxcave.agxenvs.assets import MeshObject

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
        self.cm: Optional[agx.ContactMaterial] = None

    def _prepare_entity(
        self,
        entity_ref,
    ) -> Tuple[agx.Material, Optional[Callable[[agx.ContactMaterial], None]]]:
        """
        Resolve a material reference and return the
        (material, optional friction_fn as implemented by the articulation asset).
        TODO Add support for BodyRef and GeometryRef
        """

        if isinstance(entity_ref, ArticulationMaterialRef):
            asset = self.get_asset(entity_ref.asset_name)
            if not isinstance(asset, Articulation):
                raise TypeError(
                    f"Asset {entity_ref.asset_name!r} is not an Articulation"
                )
            mat = asset.get_material(entity_ref.asset_attribute)
            friction = getattr(asset, "configure_friction_model", None)
            return mat, friction

        if isinstance(entity_ref, TerrainMaterialRef):
            if self.terrain is None:
                raise RuntimeError("Cannot get terrain material before generation")
            mat = self.terrain.get_material(entity_ref.variant)
            return mat, None
        
        if isinstance(entity_ref, RigidObjectMaterialRef):
            asset = self.get_asset(entity_ref.asset_name)
            if not isinstance(asset, MeshObject):
                raise TypeError(
                    f"Asset {entity_ref.asset_name!r} is not a MeshObject/Rigid body"
                )
            # MeshObject creates one agx.Material per body in its constructor
            mat = asset.get_material()
            return mat, None

        raise TypeError(
            f"Unsupported material-ref type {type(entity_ref).__name__!r}; "
            "expected ArticulationMaterialRef or TerrainMaterialRef"
        )

    def setup(self) -> None:
        """
        Create or get the contact material and set up friction models.
        """
        mat1, friction_handle1 = self._prepare_entity(self.cfg.entity1)
        mat2, friction_handle2 = self._prepare_entity(self.cfg.entity2)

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

        # assets like articulation may require special friction models, e.g. between
        # tracks and terrain.
        for friction_handle in (friction_handle1, friction_handle2):
            if friction_handle:
                friction_handle(cm)

        self.cm = cm

    def update_parameters(self, cfg: ContactMaterialParametersCfg) -> None:
        self.cfg.parameters = cfg
        self.apply_parameters()

    def apply_parameters(self) -> None:
        if self.cm is None:
            raise RuntimeError("ContactMaterial.setup() must be called first")
        cfg: ContactMaterialParametersCfg = self.cfg.parameters
        set_material_parameters_from_cfg(cfg, self.cm)
