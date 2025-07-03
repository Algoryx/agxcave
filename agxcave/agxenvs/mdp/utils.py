# Viktor Wiberg | viktor.wiberg@algoryx.com

from dataclasses import fields
from typing import Any, Dict

from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialParametersCfg
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg


def extract_non_none_params(
    cfg: ContactMaterialParametersCfg | TerrainBulkPropertiesCfg
) -> Dict[str, Any]:
    """
    Return a dict of {field_name: value} for every field in `cfg`
    whose value is not None.
    """
    return {
        f.name: getattr(cfg, f.name)
        for f in fields(cfg)
        if getattr(cfg, f.name) is not None
    }
