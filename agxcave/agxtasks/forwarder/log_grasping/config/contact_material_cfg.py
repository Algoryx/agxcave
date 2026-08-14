from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    TerrainMaterialRef,
)


LOG_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="log_pile", material_name="LogMaterial"),
    entity2=TerrainMaterialRef(variant="terrain"),
    mode="create",
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=10e7,
        restitution=0.0,
        friction_coefficient=1.0,
        rolling_resistance_coefficient=1.0,
    ),
    friction_model=FrictionModelCfg(),
)
