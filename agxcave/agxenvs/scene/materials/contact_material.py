from typing import Callable, Optional, Tuple
from dataclasses import fields

import agx
import agxSDK


from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.terrains import TerrainModel
from agxcave.agxenvs.utils.string import to_camel_case

from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    ContactMaterialCfg,
    TerrainMaterialRef,
    ArticulationMaterialRef,
)


class ContactMaterial:
    """
    Encapsulates creation/configuration of a contact material between two entities,
    handling both material resolution and optional friction model application.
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

    def apply_parameters(self) -> None:
        if self.cm is None:
            raise RuntimeError("ContactMaterial.setup() must be called first")

        cfg: ContactMaterialParametersCfg = self.cfg.parameters

        def _dispatch(setter, val):
            # Recurse for tuple of tuples
            if isinstance(val, tuple) and all(isinstance(v, tuple) for v in val):
                for sub in val:
                    _dispatch(setter, sub)
            elif isinstance(val, tuple):
                setter(*val)
            elif isinstance(val, (float, bool)):
                setter(val)
            else:
                raise ValueError(f"Unsupported parameter value: {val!r}")

        for f in fields(cfg):
            param_name = f.name
            value = getattr(cfg, param_name)
            if value is None:
                continue

            param_name_camel = to_camel_case(param_name, to='CC')
            setter = getattr(self.cm, f"set{param_name_camel}")
            _dispatch(setter, value)
