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
from agxcave.agxenvs.terrains import TerrainModelCfg, GaussianFnCfg
from agxcave.agxenvs import mdp

from agxcave.agxtasks.excavator.excavate_base_cfg import (
    ExcavatorSceneCfg,
    EventsCfg,
    ExcavatorBaseEnvCfg,
)


@configclass
class TrenchingSceneCfg(ExcavatorSceneCfg):
    # override the terrain from Excavator Scene, basically just to show it can be done.
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        height_fn_cfg=GaussianFnCfg(
            amplitude=1,
            center=(0.0, 5.0),
            sigma_x=2.0,
            sigma_y=1.0,
        ),
        render_heights=False,
        render_compaction=True,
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
