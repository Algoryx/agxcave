# Viktor Wiberg | viktor.wiberg@algoryx.com

import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import CurriculumTermCfg
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    ParamDirection,
)
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs import mdp
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import HeightScannerCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)
from agxcave.agxtasks.excavator import mdp as excavator_mdp

# Currently, these are the ones which one can parameterize
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxenvs.terrains.artificial_terrains_cfg import (
    AndFlatInCenterCfg,
    LoadOrGenerateAndSetSlopeCfg,
    AndSetDifficulty,
    AndChanceOfAlreadyDug,
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KOMATSU_EXCAVATOR_CFG

    # Set delays to 0
    for controller in robot.controllers.values():
        controller.min_delay = 0
        controller.max_delay = 0

    # override the terrain from Excavator Scene, basically just to show it can be done.
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        render_heights=False,
        render_compaction=True,
        num_elements_x=150,
        num_elements_y=150,
        element_size=0.2,
        # artificial_terrains_cfg=DONUT_HILL,
        # artificial_terrains_cfg=AndChanceOfAlreadyDug(),
        artificial_terrains_cfg=LoadOrGenerateAndSetSlopeCfg(slope_deg=1)
        + AndFlatInCenterCfg(pitch_deg=5)
        + AndSetDifficulty(difficulty=0.2)
        + AndChanceOfAlreadyDug(),
        regenerate_each_episode=True,
    )
    scanner = HeightScannerCfg(
        frame_name=f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.Bucket.G_ObserverBucketEdge",
        size=(1.0, 0.0),
        shape=(5, 1),
        offset=(-0.5, 0),
        debug_vis=True,
        update_terrain_heights_every="reset",
        relative_heights_frame_name=f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.Body.B1_ObserverBase",
        heights_offset=-1.4859372405066245,  # lower to ground level
    )
    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG

    # height scanner from base,
    scanner2 = HeightScannerCfg(
        frame_name=f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.Body.B1_ObserverBase",
        size=(-5.0, 0.0),
        shape=(10, 1),
        offset=(5, 0),
        debug_vis=True,
        update_terrain_heights_every="reset",
    )



@configclass
class ActionCfg:
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
            "bucket_rot_hinge_joint",
            "bucket_left_tilt_prismatic_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.3,
            "arm_hinge_joint": 0.3,
            "bucket_curl_hinge_joint": 0.8,
            "bucket_rot_hinge_joint": 0.35,
            "bucket_left_tilt_prismatic_joint": 0.1,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
            "bucket_rot_hinge_joint": (-0.9, 0.9),
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.robot_joint_positions,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
                ),
            },
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.robot_joint_velocities,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
                ),
            },
        )
        normalized_joint_forces = ObservationTermCfg(
            func=mdp.joint_effort_norm,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_prismatic_joint",
                    "boom_right_prismatic_joint",
                    "arm_prismatic_joint",
                    "bucket_curl_prismatic_joint",
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
                    "bucket_right_tilt_prismatic_joint",
                ),
            },
        )
        bucket_position_rel_cabin = ObservationTermCfg(
            func=excavator_mdp.ee_lin_pos_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=excavator_mdp.ee_lin_vel_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        cabin_pitch = ObservationTermCfg(
            func=mdp.robot_pitch_from_ypr,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
        )
        last_action = ObservationTermCfg(func=mdp.last_action)
        scanner = ObservationTermCfg(
            func=mdp.observations.height_scan,
            params={"scanner_cfg": SceneEntityCfg(name="scanner")},
        )

        # scanner2 = ObservationTermCfg(
        #     func=mdp.observations.height_scan,
        #     params={"scanner_cfg": SceneEntityCfg(name="scanner2")},
        # )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    randomize_terrain_bulk_props: EventTermCfg | None = EventTermCfg(
        func=mdp.randomize_terrain_bulk_properties,
        mode="reset",
        params={
            "low": TerrainBulkPropertiesCfg(cohesion=0, friction_angle=float(np.deg2rad(10))),
            "high": TerrainBulkPropertiesCfg(cohesion=100, friction_angle=float(np.deg2rad(50))),
        },
    )
    randomize_tool_terrain_cm_params: EventTermCfg | None = EventTermCfg(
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

    randomize_attachment: EventTermCfg | None = EventTermCfg(
        func=mdp.reset_joints_to_ground_pose,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "distance_range": (2.0, 4.5),
            "scanner_cfg": SceneEntityCfg(name="scanner2"),
            "height_above_range": [0.2, 0.2],
            "angle_range": [-np.pi*0.2, -np.pi*0.2],
        },
    )

    update_terrain_difficulty: EventTermCfg | None = EventTermCfg(
        func=mdp.update_terrain_difficulty,
        mode="reset",
        params={
            "terrain_cfg": SceneEntityCfg(name="terrain"),
        },
    )

    # sample_pullup_distance: EventTermCfg | None = EventTermCfg(
    #     func=mdp.sample_parameter,
    #     mode="reset",
    #     params={
    #         "parameter_name": "pullup_distance",
    #         "parameter_limits": [2.0, 3.5],
    #         "distribution": "uniform",
    #     },
    # )
    #
    # sample_maximum_depth: EventTermCfg | None = EventTermCfg(
    #     func=mdp.sample_parameter,
    #     mode="reset",
    #     params={
    #         "parameter_name": "maximum_depth",
    #         "parameter_limits": [-1.0, -0.5],
    #         "distribution": "uniform",
    #     },
    # )


@configclass
class RewardsCfg:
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

    slow_down_reward = RewardTermCfg(
        func=excavator_mdp.slow_down_reward,
        weight=1.0/5,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "terminal_bucket_height_range": [0.0, 0.8],
            "terminal_fill_ratio_range": [0.25, 0.5],
        },
    )

    bucket_angle_target_reward = RewardTermCfg(
        func=excavator_mdp.bucket_angle_target_reward,
        weight=1.0/90,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "terminal_bucket_height_range": [0.0, 0.8],
            "terminal_fill_ratio_range": [0.25, 0.5],
        },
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
        weight=0.2e-7,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    # # R4 Max-depth tracking
    # max_depth_tracking = RewardTermCfg(
    #     func=excavator_mdp.max_depth_tracking_reward,
    #     weight=0.004,
    #     params={
    #         "robot_cfg": SceneEntityCfg("robot"),
    #         "scaling": -0.1,
    #         'max_depth_threshold': 'maximum_depth',
    #     },
    # )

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

    # digging direction
    dig_direction = RewardTermCfg(
        func=excavator_mdp.digging_direction_reward,
        weight=0.05,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "frame_name": f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.Bucket.G_ObserverBucketEdge",
        },
    )



@configclass
class TerminationsCfg:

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
            "speed_target": 0.0,
            "speed_threshold_range": [1.0, 0.1],
            "angle_target": 40.0,
            "angle_threshold": 10.0,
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
    bucket_velocity = TerminationTermCfg(
        func=excavator_mdp.bucket_velocity_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "threshold": [3.0, 1.5],
        },
    )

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
    # max_depth = TerminationTermCfg(
    #     func=excavator_mdp.max_depth_termination,
    #     time_out=False,
    #     params={
    #         "robot_cfg": SceneEntityCfg("robot"),
    #         "threshold": -0.5,
    #     },
    # )
    #
    # # T7: Pullup distance
    # pullup_distance: TerminationTermCfg | None = TerminationTermCfg(
    #     func=excavator_mdp.pullup_distance_termination,
    #     time_out=False,
    #     params={
    #         "robot_cfg": SceneEntityCfg("robot"),
    #     },
    # )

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
class CurriculumCfg:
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
class TrenchingEnvCfg(ManagerBasedEnvCfg):

    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: SceneCfg = SceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculums: CurriculumCfg = CurriculumCfg()
    decimation: int = 4
