# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

import math
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import JointActionTerm, JointActionCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
    STONE_TERRAIN_CFG,
    STONE_PARTICLE_CFG,
)
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.assets import MeshObjectCfg
import agxcave.agxenvs.assets.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
import agxcave.agxtasks.excavator.rock_capturing.mdp as mdp


@configclass
class RockCapturingSceneCfg(InteractiveSceneCfg):
    
    def __post_init__(self):
        """Initialize scene and create target frame visualization"""
        super().__post_init__()
        # Frame creation will be handled in InteractiveScene after all assets are loaded
    
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KOMATSU_EXCAVATOR_CFG
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        render_heights=False,
        render_compaction=True,
    )
    stone = MeshObjectCfg(
        name="stone",
        mesh_file="convex_stones/convex_rock2.obj",
        scale=(0.0005, 0.0005, 0.0008),
        density=2000.0,
        color=(0.3, 0.3, 0.3),  # dark gray
        init_state=MeshObjectCfg.InitialStateCfg(pos=(0.2, 4, 0.5)),
        cm_frame_visual=True,
    )
    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG

    # Target position
    target_position = (0.2, 4.0, 2.0)



@configclass
class ActionCfg:
    boom = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.boom_velocity_input,
        scale=0.1,
        clip=(-0.5, 0.5),
    )
    arm = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.arm_velocity_input,
        scale=0.1,
        clip=(-0.5, 0.5),
    )
    bucket_curl = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_curl_velocity_input,
        scale=0.1,
        clip=None,
    )
    bucket_rot = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_rot_velocty_input,
        scale=0.6,
        clip=(-0.9, 0.9),
    )
    bucket_tilt = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_tilt_velocity_input,
        scale=0.1,
    )


@configclass
class RewardsCfg:
    # Primary task rewards
    #bucket_approach_stone = RewardTermCfg(
    #    func=mdp.bucket_approach_stone_reward,
    #    weight=3.0,  # HIGH - this drives the bucket to stone
    #    params={
    #        "robot_cfg": SceneEntityCfg(name="robot"),
    #        "object_cfg": SceneEntityCfg(name="stone"),
    #        "k_approach": 5.0,
    #    }
    #)

    # Bonus when close enough to grasp
    # grasp_bonus = RewardTermCfg(
    #     func=mdp.rock_grasp_bonus,
    #     weight=5.0,  # Big bonus for achieving grasp
    #     params={
    #         "robot_cfg": SceneEntityCfg(name="robot"),
    #         "object_cfg": SceneEntityCfg(name="stone"),
    #         "grasp_threshold": 0.5,  # 50cm
    #     }
    # )
    # Bonus when stone is inside bucket
    #stone_inside_bucket = RewardTermCfg(
    #    func=mdp.stone_inside_bucket_reward,
    #    weight=8.0,  # High reward for actual scooping
    #    params={
    #        "robot_cfg": SceneEntityCfg(name="robot"),
    #        "object_cfg": SceneEntityCfg(name="stone")
    #    }
    #)
#
    ## Move stone to target (only active when carrying)
    #rock_to_target = RewardTermCfg(
    #    func=mdp.rock_position_to_target_reward,
    #    weight=2.0,
    #    params={
    #        "robot_cfg": SceneEntityCfg(name="robot"),
    #        "object_cfg": SceneEntityCfg(name="stone"),
    #        "k_pos": 10.0,
    #    }
    #)
#
    ## bucket_orientation = RewardTermCfg(
    ##     func=mdp.bucket_orientation_for_scooping_reward,
    ##     weight=3.0,  # NEW: strong enough to matter near the rock
    ##     params={"robot_cfg": SceneEntityCfg(name="robot"),
    ##             "object_cfg": SceneEntityCfg(name="stone")}
    ## )
    ## Big bonus for task completion
    #task_completion = RewardTermCfg(
    #    func=mdp.task_completion_bonus,
    #    weight=1.0,
    #    params={
    #        "object_cfg": SceneEntityCfg(name="stone"),
    #        "target_threshold": 0.5,
    #    }
    #)
    ## Control smoothness
    #action_smoothness = RewardTermCfg(
    #    func=mdp.action_smoothness_penalty,
    #    weight=0.1,  # Small weight
    #    params={}
    #)
#
    #chassis_stability = RewardTermCfg(
    #    func=mdp.chassis_stability_reward,
    #    weight=0.2,
    #    params={
    #        "robot_cfg": SceneEntityCfg(name="robot"),
    #        "k_tilt": 5.0,
    #    }
    #)
    dummy_reward = RewardTermCfg(
        func=mdp.dummy_reward,
        weight=1.0,
        params={}
    )

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.signal_values,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "signal_names": [
                    "pos_l_boom_cyl",  # pos_r_boom_cyl gives the same value
                    "pos_arm_cyl",
                    "pos_bucket_cyl",
                    "pos_bucket_hinge",
                    "pos_bucket_l_tilt_cyl",
                ],
            },
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.signal_values,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "signal_names": [
                    "vel_l_boom_cyl",
                    "vel_arm_cyl",
                    "vel_bucket_cyl",
                    "vel_bucket_hinge",
                    "vel_bucket_l_tilt_cyl",
                ],
            },
        )
        normalized_joint_forces = ObservationTermCfg(
            func=mdp.joint_effort_norm,
            params={
                "joint_motor_names": [
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.left_boom_cyl.cyl_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.arm_cyl.cyl_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.bucket_cyl.cyl_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.bucket_rot_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.left_tilt_cyl.cyl_motor",
                ],
            },
        )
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
            }
        )
    
        bucket_position_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_pos_c,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_vel_c,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )

        cabin_pitch = ObservationTermCfg(
            func=mdp.robot_pitch_from_ypr,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
        )

        last_action = ObservationTermCfg(func=mdp.last_action)

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )
    # task completion when stone reaches target
    task_done = TerminationTermCfg(
        func=mdp.stone_position_reached,
        time_out=False,  # This is a success termination, not a timeout
        params={
            "object_cfg": SceneEntityCfg(name="stone"),
            "threshold": 0.1  # meters - stone must be within 0.1m of target
        }
    )


@configclass
class EventsCfg:
    randomize_attachment = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightBoomPrismatic": (0.15, 0.15),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.ArmPrismatic": (0.4, 0.4),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.BucketPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.TiltRotHinge": (0, 0),
            },
        },
    )
    # randomize_terrain_bulk_props = EventTermCfg(
    #     func=mdp.randomize_terrain_bulk_properties,
    #     mode="reset",
    #     params={
    #         "low": TerrainBulkPropertiesCfg(
    #             cohesion=0, friction_angle=math.radians(10)
    #         ),
    #         "high": TerrainBulkPropertiesCfg(
    #             cohesion=100, friction_angle=math.radians(50)
    #         ),
    #     },
    # )
    # randomize_tool_terrain_cm_params = EventTermCfg(
    #     func=mdp.randomize_contact_material_parameters,
    #     mode="reset",
    #     params={
    #         "cm_cfg": SceneEntityCfg(name="bucket_terrain_cm"),
    #         "low": ContactMaterialParametersCfg(
    #             friction_coefficient=(
    #                 0.1, ParamDirection.BOTH_PRIMARY_AND_SECONDARY
    #             )
    #         ),
    #         "high": ContactMaterialParametersCfg(
    #             friction_coefficient=(
    #                 1.0, ParamDirection.BOTH_PRIMARY_AND_SECONDARY
    #             )
    #         ),
    #     },
    # )

    reset_stone = EventTermCfg(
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
class RockCapturingEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: RockCapturingSceneCfg = RockCapturingSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 1
    events: EventsCfg = EventsCfg()
