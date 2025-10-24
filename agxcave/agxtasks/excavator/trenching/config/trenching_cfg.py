# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Optional
import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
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
    TerminationsCfg,
    ObservationsCfg,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import CurriculumTermCfg

from agxcave.agxtasks.excavator import mdp as excavator_mdp

from agxcave.agxenvs.terrains.artificial_terrains_cfg import (
    FLAT,
    GAUSSIAN_HILL,
    GAUSSIAN_HILL_2,
    GAUSSIAN_HILL_RANDOM_3,
    ANGLED_PLANE,
    DONUT_HILL,
    GAUSSIAN_HILLS_WITH_SAMPLED_LOCATIONS,
    MOUNTANS_IN_HORIZON,
    SINUS_X,
    SINUS_R,
    FUNCTION_XY,
    ROCKS,
    SCATTERED_ROCKS,
    LUNAR,
    SAVE,
    LOAD,
    EXTENT,
    GROUND_FROM_NOISE,
    GROUND_FROM_NOISE_SAVE,
    GROUND_FROM_NOISE_LOAD,
    GROUND_FROM_NOISE_LOAD_SET_SLOPE_AND_ROUGHNESS,
    GROUND_FROM_NOISE_LOAD_SAMPLE_SLOPE,
    SPLIT_AND_STACK,
    FLAT_IN_CENTER,
    AND_FLAT_IN_CENTER,
)

# Currently, these are the ones which one can parameterize
from agxcave.agxenvs.terrains.artificial_terrains_cfg import (
    FlatCfg,
    AngledPlaneCfg,
    AndFlatInCenterCfg,
    GaussianHillCfg,
    GaussianHillRandomCfg,
    MountansInHorizonCfg,
    ExplicitFunctionCfg,
    AndSaveCfg,
    LoadCfg,
    LoadOrGenerateAndSetSlopeCfg,
    AndSetDifficulty,
    AndChanceOfAlreadyDug,
    FlatCfg,
    AngledPlaneCfg,
    AndFlatInCenterCfg,
    GaussianHillCfg,
    GaussianHillRandomCfg,
    MountansInHorizonCfg,
    ExplicitFunctionCfg,
    AndSaveCfg,
    LoadCfg,
    LoadOrGenerateAndSetSlopeCfg,
    AndSetDifficulty,
)


from agxcave.agxenvs.sensors import HeightScannerCfg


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
        # artificial_terrains_cfg=DONUT_HILL,
        # artificial_terrains_cfg=AndChanceOfAlreadyDug(),
        artificial_terrains_cfg=LoadOrGenerateAndSetSlopeCfg(slope_deg=1)
        + AndFlatInCenterCfg()
        + AndSetDifficulty(difficulty=0.2)
        + AndChanceOfAlreadyDug(),
        regenerate_each_episode=True,
    )
    scanner = HeightScannerCfg(
        frame_name="bucket_tip",
        size=(1.0, 0.0),
        shape=(5, 1),
        offset=(-0.5, 0),
        debug_vis=True,
        update_terrain_heights_every="reset",
        bounds_error=False,
        fill_value=0.0,
    )


@configclass
class TrenchingObservationsCfg:
    @configclass
    class TrenchingPolicy(ObservationsCfg.PolicyCfg):
        scanner = ObservationTermCfg(
            func=mdp.observations.height_scan,
            params={"scanner_cfg": SceneEntityCfg(name="scanner")},
        )

        pullup_distance = ObservationTermCfg(
            func=mdp.observations.get_parameter,
            params={"parameter_name": "pullup_distance", "fill": 0},
        )

        maximum_depth = ObservationTermCfg(
            func=mdp.observations.get_parameter,
            params={"parameter_name": "maximum_depth", "fill": 0},
        )

    policy = TrenchingPolicy()


@configclass
class TrenchingEventsCfg(EventsCfg):
    randomize_terrain_bulk_props: Optional[EventTermCfg] = EventTermCfg(
        func=mdp.randomize_terrain_bulk_properties,
        mode="reset",
        params={
            "low": TerrainBulkPropertiesCfg(cohesion=0, friction_angle=float(np.deg2rad(10))),
            "high": TerrainBulkPropertiesCfg(cohesion=100, friction_angle=float(np.deg2rad(50))),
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
    randomize_attachment = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightBoomPrismatic": (0.05, 0.06),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.ArmPrismatic": (0.0, 0.1),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.BucketPrismatic": (-0.55, -0.45),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.TiltRotHinge": (0, 0),
            },
        },
    )

    sample_pullup_distance = EventTermCfg(
        func=mdp.sample_parameter,
        mode="reset",
        params={
            'parameter_name': "pullup_distance",
            'parameter_limits': [2.0, 3.5],
            'distribution': 'uniform',
        },
    )

    sample_maximum_depth = EventTermCfg(
        func=mdp.sample_parameter,
        mode="reset",
        params={
            'parameter_name': "maximum_depth",
            'parameter_limits': [-1.0, -0.5],
            'distribution': 'uniform',
        },
    )

@configclass
class TrenchingRewardsCfg:
    # Sparse rewards
    full_bucket_reward = RewardTermCfg(
        func=excavator_mdp.full_bucket_reward,
        weight=10.0,
        params={},
    )

    partially_filled_bucket_reward = RewardTermCfg(
        func=excavator_mdp.partially_filled_bucket_reward,
        weight=5.0,
        params={},
    )

    negative_termination_reward = RewardTermCfg(
        func=excavator_mdp.negative_termination_reward,
        weight=-1.0,
        params={},
    )

    # ## Dense rewards ###
    # R1 Move down
    move_down = RewardTermCfg(
        func=excavator_mdp.move_down_reward,
        weight=0.02,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    # R2 Filling
    filling = RewardTermCfg(
        func=excavator_mdp.filling_reward,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "fill_threshold": 0.35,  # NOTE Must be same as for bucket_full_enough termination
        },
    )

    # R3 Power
    power = RewardTermCfg(
        func=excavator_mdp.power_reward,
        weight=1e-7,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    # R4 Max-depth tracking
    max_depth_tracking = RewardTermCfg(
        func=excavator_mdp.max_depth_tracking_reward,
        weight=0.004,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "scaling": -0.1,
            'max_depth_threshold': 'max_depth',
        },
    )

    # R5 Close bucket
    close = RewardTermCfg(
        func=excavator_mdp.bucket_curling_velocity_reward,
        weight=0.1,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    smooth_action = RewardTermCfg(
        func=excavator_mdp.smooth_action_penalty, weight=0.00075, params={}
    )


@configclass
class TrenchingTerminationsCfg(TerminationsCfg):

    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=excavator_mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )

    # T1 Full fucket
    full_bucket = TerminationTermCfg(
        func=excavator_mdp.full_bucket_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "fill_threshold": 0.35,
            "height_threshold": 1.25,
            "terminal_bucket_height_range": [0.0, 0.8],
            "terminal_fill_ratio_range": [0.25, 0.5],
            # "difficulty": 0.5,  # XXX: test
        },
    )

    # T2 Partially filled bucket
    partially_filled_bucket = TerminationTermCfg(
        func=excavator_mdp.partially_filled_bucket_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "fill_threshold": 0.35,
            "height_threshold": 1.25,
            "terminal_bucket_height_range": [0.0, 0.8],
            "terminal_fill_ratio_range": [0.25, 0.5],
        },
    )

    # T3 Bucket velocity
    # bucket_velocity = TerminationTermCfg(
    #     func=excavator_mdp.bucket_velocity_termination,
    #     time_out=False,
    #     params={
    #         "robot_cfg": SceneEntityCfg("robot"),
    #         "threshold": 1.0,
    #     },
    # )

    # T5 Base motion
    base_motion: TerminationTermCfg | None = TerminationTermCfg(
        func=excavator_mdp.base_motion_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "threshold": 0.1,
        },
    )

    # T6: Max depth
    max_depth = TerminationTermCfg(
        func=excavator_mdp.max_depth_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "threshold": "maximum_depth",
        },
    )

    # T7: Pullup distance
    pullup_distance = TerminationTermCfg(
        func=excavator_mdp.pullup_distance_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    # T9: Bucket height above soil
    bucket_height_above_soil: TerminationTermCfg | None = TerminationTermCfg(
        func=excavator_mdp.bucket_height_above_soil_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "threshold": 2.5,
        },
    )


@configclass
class TrenchingCurriculumCfg:
    # Update difficulty parameter depending on success rate
    difficulty = CurriculumTermCfg(
        func=mdp.DifficultyCurriculum,
        params={
            "downgrade_level": 0.3,
            "upgrade_level": 0.7,
            "maxlen": 10,
            "increment": 0.1,
            "difficulty": 0.0,  # XXX: Initial difficulty
        },
    )


@configclass
class TrenchingEnvCfg(ExcavatorBaseEnvCfg):
    # override only those that we changed
    # NOTE: We also want to change the observation, but this
    # is just to show an example
    scene: TrenchingSceneCfg = TrenchingSceneCfg()
    events: TrenchingEventsCfg = TrenchingEventsCfg()
    rewards: TrenchingRewardsCfg = TrenchingRewardsCfg()
    terminations: TrenchingTerminationsCfg = TrenchingTerminationsCfg()
    curriculums: TrenchingCurriculumCfg = TrenchingCurriculumCfg()
    observations: TrenchingObservationsCfg = TrenchingObservationsCfg()
