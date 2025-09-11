# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

import math
from typing import Optional
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import CurriculumTermCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    STONE_TERRAIN_CFG,
    STONE_PARTICLE_CFG,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.assets import MeshObjectCfg
from agxcave.agxtasks.excavator import mdp
from agxcave.agxtasks.excavator.excavate_base_cfg import (
    ExcavatorSceneCfg,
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
        init_state=MeshObjectCfg.InitialStateCfg(pos=(0.1, 4, 0.3)),
        cm_frame_visual=True,
    )
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG

    # Target position
    target_position = (0.2, 4.0, 2.0)


@configclass
class RockObservationsCfg:
    @configclass
    class RockPolicyCfg(ObservationGroupCfg):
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
        rock_pos_rel_cabin = ObservationTermCfg(
            func=mdp.rock_pos_rel_cabin,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "body_cfg": SceneEntityCfg(name="stone"),
            },
        )
        bucket_position_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_pos_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_vel_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        cabin_pitch = ObservationTermCfg(
            func=mdp.robot_pitch_from_ypr,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
        )
        last_action = ObservationTermCfg(
            func=mdp.last_action
        )
        
        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = True

    policy: RockPolicyCfg = RockPolicyCfg()


@configclass
class RockTerminationsCfg(TerminationsCfg):

    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )

    too_deep_termination = TerminationTermCfg(
        func=mdp.too_deep_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "depth_threshold": -1.0,  # Terminate if bucket goes below this z-coordinate
        }
    )
    
    stone_x_distance_termination = TerminationTermCfg(
        func=mdp.stone_x_distance_termination,
        time_out=False,
        params={
            "stone_cfg": SceneEntityCfg("stone"),
            "x_distance_threshold": 0.5,  # Terminate if stone moves more than 0.5 units away on x-axis
        }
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
                "x": (0.1, 0.1),
                "y": (4, 4),  # no variation in y
                "z": (0.3, 0.3),  # no variation in z
            },
            "limit_range": {
                "x": (0.1, 0.1),
                "y": (2.5, 6.5),   # wide final variation
                "z": (0.3, 0.3),   # wide final variation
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
class RockRewardsCfg:
    rock_reach = RewardTermCfg(
        func=mdp.rock_reach_reward,
        # Increase the overall importance of the main task
        weight=15, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "desired_height": 2.0,
        }
    )
    too_deep_penalty = RewardTermCfg(
        func=mdp.too_deep_penalty,
        # Increase penalty
        weight=-10,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "depth_threshold": -0.8,
        }
    )
    chassis_stability_penalty = RewardTermCfg(
        func=mdp.chassis_stability_penalty,
        # Significantly increase penalty for instability
        weight=-20,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "min_threshold": 0.087,
        }
    )
    lateral_stone_punishment = RewardTermCfg(
        func=mdp.lateral_stone_punishment,
        # Slightly increase punishment
        weight=-2,
        params={
            "stone_cfg": SceneEntityCfg("stone"),
            "target_y": 4.0,
            "tolerance": 0.75,
            "max_height_threshold": 0.5,
        }
    )
    smooth_movement = RewardTermCfg(
        func=mdp.smooth_control_reward,
        # Increase reward for smooth actions
        weight=0.05,
        params={}
    )

@configclass
class RockCurriculumCfg:
    smooth_movement_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "smooth_movement",
            "weight": 1.0,  # Increase reward for smooth actions
            "num_steps": 150_000,
        }
    )

    # Excavator position curriculum - starts with excavator in easier joint positions
    excavator_position = CurriculumTermCfg(
        func=mdp.ExcavatorPositionCurriculum,
        params={
            "start_steps_per_env": 40_000,
            "end_steps_per_env": 200_000,
        }
    )
    # Rock position curriculum - starts with rocks in easier positions
    rock_position = CurriculumTermCfg(
        func=mdp.RockPositionCurriculum,
        params={
            "start_steps_per_env": 150_000,
            "end_steps_per_env": 350_000,
        }
    )

@configclass
class RockCapturingEnvCfg(ExcavatorBaseEnvCfg):
    # override only those we altered
    scene: RockCapturingSceneCfg = RockCapturingSceneCfg()
    observations: RockObservationsCfg = RockObservationsCfg()
    terminations: RockTerminationsCfg = RockTerminationsCfg()
    events: RockEventsCfg = RockEventsCfg()
    rewards: RockRewardsCfg = RockRewardsCfg()
    curriculums: RockCurriculumCfg = RockCurriculumCfg()
