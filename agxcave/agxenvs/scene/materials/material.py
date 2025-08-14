# Viktor Wiberg | viktor.wiberg@algoryx.com

from dataclasses import fields

import agx
import agxTerrain

from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialParametersCfg
from agxcave.agxenvs.utils.string import to_camel_case
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainBulkPropertiesCfg


def set_material_parameters_from_cfg(
    cfg: ContactMaterialParametersCfg | TerrainBulkPropertiesCfg,
    material: agx.ContactMaterial | agx.Material | agxTerrain.BulkProperties
) -> None:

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

        param_name_camel = to_camel_case(param_name, to="CC")
        setter = getattr(material, f"set{param_name_camel}")
        _dispatch(setter, value)


def apply_material(material: agx.Material, body: agx.RigidBody) -> None:
    """
    Helper to apply material to all geometries that have collisions enabled.
    """
    for g in body.getGeometries():  # type: ignore
        if g.getEnableCollisions():
            g.setMaterial(material)
