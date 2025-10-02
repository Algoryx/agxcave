# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Optional
import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import (
    EventTermCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    ParamDirection,
)
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxenvs import mdp

from agxcave.agxtasks.excavator.excavate_base_cfg import (
    ExcavatorSceneCfg,
    EventsCfg,
    ExcavatorBaseEnvCfg,
)

from agxcave.agxenvs.terrains.artificial_terrains_cfg import (
    FLAT, GAUSSIAN_HILL, GAUSSIAN_HILL_2, GAUSSIAN_HILL_RANDOM_3,
    ANGLED_PLANE, DONUT_HILL, GAUSSIAN_HILLS_WITH_SAMPLED_LOCATIONS,
    MOUNTANS_IN_HORIZON, SINUS_X, SINUS_R, FUNCTION_XY,
    ROCKS, SCATTERED_ROCKS, LUNAR, SAVE, LOAD, EXTENT,
    GROUND_FROM_NOISE, GROUND_FROM_NOISE_SAVE, GROUND_FROM_NOISE_LOAD,
    GROUND_FROM_NOISE_LOAD_SET_SLOPE_AND_ROUGHNESS,
    GROUND_FROM_NOISE_LOAD_SAMPLE_SLOPE, SPLIT_AND_STACK,
    FLAT_IN_CENTER, AND_FLAT_IN_CENTER,
)

# Currently, these are the ones which one can parameterize
from agxcave.agxenvs.terrains.artificial_terrains_cfg import (
    FlatCfg, AngledPlaneCfg, AndFlatInCenterCfg, GaussianHillCfg,
    GaussianHillRandomCfg, MountansInHorizonCfg, ExplicitFunctionCfg,
    AndSaveCfg, LoadCfg, LoadOrGenerateAndSetSlopeCfg,
    AndSetDifficulty
)


@configclass
class TrenchingSceneCfg(ExcavatorSceneCfg):
    # override the terrain from Excavator Scene, basically just to show it can be done.
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        render_heights=False,
        render_compaction=True,
        num_elements_x=300,
        num_elements_y=300,
        element_size=0.1,
        artificial_terrains_cfg=FlatCfg(),
        regenerate_each_episode=True,
    )


@configclass
class TrenchingEventsCfg(EventsCfg):
    randomize_terrain_bulk_props: Optional[EventTermCfg] = EventTermCfg(
        func=mdp.randomize_terrain_bulk_properties,
        mode="reset",
        params={
            "low": TerrainBulkPropertiesCfg(cohesion=0, friction_angle=np.deg2rad(10)),
            "high": TerrainBulkPropertiesCfg(cohesion=100, friction_angle=np.deg2rad(50)),
        },
    )
    randomize_tool_terrain_cm_params: Optional[EventTermCfg] = EventTermCfg(
        func=mdp.randomize_contact_material_parameters,
        mode="reset",
        params={
            "cm_cfg": SceneEntityCfg(name="bucket_terrain_cm"),  # name from SceneCfg
            "low": ContactMaterialParametersCfg(
                friction_coefficient=(0.1, ParamDirection.BOTH_PRIMARY_AND_SECONDARY)
            ),
            "high": ContactMaterialParametersCfg(
                friction_coefficient=(1.0, ParamDirection.BOTH_PRIMARY_AND_SECONDARY)
            ),
        },
    )


@configclass
class TrenchingEnvCfg(ExcavatorBaseEnvCfg):
    # override only those that we changed
    # NOTE: We also want to change the observation, reward, and the termination, but this
    # is just to show an example
    scene: TrenchingSceneCfg = TrenchingSceneCfg()
    events: TrenchingEventsCfg = TrenchingEventsCfg()
