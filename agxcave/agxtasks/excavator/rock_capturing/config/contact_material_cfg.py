from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    TerrainMaterialRef,
)


STONE_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="stone", material_name="StoneMaterial"),
    entity2=TerrainMaterialRef(variant="terrain"),
    mode="create",
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=3.0e10,
        restitution=0.1,
        friction_coefficient=0.8,
        rolling_resistance_coefficient=0.2,
    ),
    friction_model=FrictionModelCfg(),
)


STONE_PARTICLE_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="stone", material_name="StoneMaterial"),
    entity2=TerrainMaterialRef(variant="particle"),
    mode="create",
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=3.0e10,
        restitution=0.05,
        friction_coefficient=0.9,
    ),
)
