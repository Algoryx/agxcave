# Viktor Wiberg | viktor.wiberg@algoryx.com

from dataclasses import fields

import agx
import agxTerrain
from enum import IntEnum 
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialParametersCfg
from agxcave.agxenvs.utils.string import to_camel_case
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainBulkPropertiesCfg


def set_material_parameters_from_cfg(
    cfg: ContactMaterialParametersCfg | TerrainBulkPropertiesCfg,
    material: agx.ContactMaterial | agx.Material | agxTerrain.BulkProperties
) -> None:

    for f in fields(cfg):
        param_name = f.name
        value = getattr(cfg, param_name)
        if value is None:
            continue

        param_name_camel = to_camel_case(param_name, to="CC")
        setter = getattr(material, f"set{param_name_camel}")

        # =================================================================
        # START: CORRECTED DISPATCH LOGIC
        # =================================================================

        # Case for nested structures like track friction, e.g., ([v, e], [v, e]) or ((v, e), (v, e))
        # The key fix is checking for `isinstance(v, (list, tuple))`.
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
            for sub_sequence in value:
                # sub_sequence is a pair like [1.0, <Enum>]
                arg1 = sub_sequence[0]
                arg2 = sub_sequence[1].value if isinstance(sub_sequence[1], IntEnum) else sub_sequence[1]
                setter(arg1, arg2)

        # Case for a simple pair, e.g., (0.4, <Enum>)
        elif isinstance(value, (list, tuple)):
            arg1 = value[0]
            arg2 = value[1].value if isinstance(value[1], IntEnum) else value[1]
            setter(arg1, arg2)

        # Case for a single value, e.g., 0.8
        else:
            setter(value)


def apply_material(material: agx.Material, body: agx.RigidBody) -> None:
    """
    Helper to apply material to all geometries that have collisions enabled.
    """
    for g in body.getGeometries():  # type: ignore
        if g.getEnableCollisions():
            g.setMaterial(material)
