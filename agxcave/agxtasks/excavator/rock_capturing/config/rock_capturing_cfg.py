# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

import math
from typing import Optional

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    STONE_TERRAIN_CFG,
    STONE_PARTICLE_CFG,
)
from agxcave.agxenvs.assets import MeshObjectCfg
from agxcave.agxtasks.excavator import mdp
from agxcave.agxtasks.excavator.excavate_base_cfg import (
    ExcavatorSceneCfg,
    ObservationsCfg,
    TerminationsCfg,
    EventsCfg,
    ExcavatorBaseEnvCfg,
)


@configclass
class RockCapturingSceneCfg(ExcavatorSceneCfg):

    stone = MeshObjectCfg(
        name="stone",
        mesh_file="convex_stones/convex_rock2.obj",
        scale=(0.0005, 0.0005, 0.0008),
        density=2000.0,
        color=(0.3, 0.3, 0.3),  # dark gray
        init_state=MeshObjectCfg.InitialStateCfg(pos=(0.2, 4, 0.5)),
        cm_frame_visual=True,
    )
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG

    # Target position
    target_position = (0.2, 4.0, 2.0)


@configclass
class RockObservationsCfg(ObservationsCfg):
    @configclass
    class RockPolicyCfg(ObservationGroupCfg):
        rock_pos_rel_bucket_tip = ObservationTermCfg(
            func=mdp.target_pos_ee,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "body_cfg": SceneEntityCfg(name="stone"),
            },
        )
        target_pos_rel_cabin = ObservationTermCfg(
            func=mdp.target_pos_relative_to_excavator,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "target_world_pos": [0.2, 4.0, 2.0],
            },
        )

    policy_rock: RockPolicyCfg = RockPolicyCfg()


@configclass
class RockTerminationsCfg(TerminationsCfg):
    # task completion when stone reaches target
    task_done = TerminationTermCfg(
        func=mdp.stone_position_reached,
        time_out=False,  # This is a success termination, not a timeout
        params={
            "object_cfg": SceneEntityCfg(name="stone"),
            "threshold": 0.1,  # meters - stone must be within 0.1m of target
        },
    )


@configclass
class RockEventsCfg(EventsCfg):
    reset_stone: Optional[EventTermCfg] = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            # Tell it which asset is the rock:
            "asset_cfg": SceneEntityCfg(name="stone"),
            # Position ranges for x, y, z:
            "position_range": {
                "x": (0.2, 0.2),
                "y": (4, 4),  # no variation in y
                "z": (0.5, 0.5),  # no variation in z
            },
            # Orientation ranges for roll, pitch, yaw (in radians):
            "orientation_range": {
                "roll": (0.0, 0.0),  # no roll variation
                "pitch": (0.0, 0.0),  # no pitch variation
                "yaw": (-math.pi, math.pi),  # full yaw variation
            },
        },
    )


@configclass
class RockCapturingEnvCfg(ExcavatorBaseEnvCfg):
    # override only those we altered
    scene: RockCapturingSceneCfg = RockCapturingSceneCfg()
    observations: RockObservationsCfg = RockObservationsCfg()
    terminations: RockTerminationsCfg = RockTerminationsCfg()
    events: RockEventsCfg = RockEventsCfg()
