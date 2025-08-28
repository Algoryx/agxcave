# Viktor Wiberg | viktor.wiberg@algoryx.com

import math
import torch  # TODO remove later
import numpy as np
import agxSDK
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
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
    STONE_TERRAIN_CFG,
    STONE_PARTICLE_CFG,
    ContactMaterialParametersCfg,
    ParamDirection,
)
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.ui import KeyboardControlCfg
from agxcave.agxenvs.assets import MeshObjectCfg
import agxcave.agxenvs.assets.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
import agxcave.agxtasks.excavator.rock_capturing.mdp as mdp


from agxcave.agxenvs.terrains import GaussianFnCfg


@configclass
class RockCapturingSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(actions_to_screen=True, observations_to_screen=True)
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
        init_state=MeshObjectCfg.InitialStateCfg(pos=(2, 1, 0.2)),
    )
    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG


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
    position_tracking = RewardTermCfg(
        func=mdp.rock_position_tracking_reward,
        weight=1.0,  # Primary objective
        params={
            "robot_cfg": SceneEntityCfg(name="robot"), 
            "object_cfg": SceneEntityCfg(name="stone"),
            "k_pos": 60.0,  # Sharpness of exponential
            "reward_scale": 1.0
        }
    )
    
    velocity_tracking = RewardTermCfg(
        func=mdp.velocity_tracking_reward, 
        weight=0.3,  # Secondary objective
        params={
            "robot_cfg": SceneEntityCfg(name="robot"),
            "k_vel": 10.0,
            "reward_scale": 0.3
        }
    )
    
    # Control quality
    action_smoothness = RewardTermCfg(
        func=mdp.action_smoothness_penalty,
        weight=0.5,  # Important for stable control
        params={
            "penalty_scale": 0.5,
            "use_l2": False  # Set True for stronger penalty
        }
    )
    
    control_effort = RewardTermCfg(
        func=mdp.control_effort_penalty,
        weight=0.001,  # Small penalty for efficiency
        params={
            "penalty_scale": 0.001
        }
    )
    
    # Safety constraints
    chassis_stability = RewardTermCfg(
        func=mdp.chassis_stability_reward,
        weight=0.2,  # Safety is important
        params={
            "robot_cfg": SceneEntityCfg(name="robot"),
            "k_tilt": 5.0,
            "reward_scale": 0.2
        }
    )
    
    joint_limits = RewardTermCfg(
        func=mdp.joint_limit_penalty,
        weight=1.0,  # Avoid joint limits
        params={
            "robot_cfg": SceneEntityCfg(name="robot"),
            "soft_limit_ratio": 0.9,
            "penalty_scale": 1.0
        }
    )
    
    # Task progress bonuses
    grasp_bonus = RewardTermCfg(
        func=mdp.rock_grasp_bonus,
        weight=2.0,  # Strong incentive when close
        params={
            "robot_cfg": SceneEntityCfg(name="robot"),
            "object_cfg": SceneEntityCfg(name="stone"),
            "grasp_threshold": 0.3,  # meters
            "bonus_scale": 2.0
        }
    )
    
    height_progress = RewardTermCfg(
        func=mdp.rock_height_progress,
        weight=0.5,  # Encourage lifting
        params={
            "object_cfg": SceneEntityCfg(name="stone"),
            "reward_scale": 0.5
        }
    )
    
    # Baseline for stability
    baseline_reward = RewardTermCfg(
        func=mdp.constant_baseline_reward,
        weight=1.0,
        params={"baseline": 0.025}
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
                    "Scene.excavator.left_boom_cyl.cyl_motor",
                    "Scene.excavator.arm_cyl.cyl_motor",
                    "Scene.excavator.bucket_cyl.cyl_motor",
                    "Scene.excavator.bucket_rot_motor",
                    "Scene.excavator.left_tilt_cyl.cyl_motor",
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

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 400},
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
            "asset_cfg": SceneEntityCfg(name="robot"),  # name from SceneCfg
            "position_range": {
                "Scene.excavator.RightBoomPrismatic": (0.15, 0.15),
                "Scene.excavator.ArmPrismatic": (0.4, 0.4),
                "Scene.excavator.BucketPrismatic": (0, 0),
                "Scene.excavator.RightTiltPrismatic": (0, 0),
                "Scene.excavator.TiltRotHinge": (0, 0),
            },
        },
    )
    #randomize_terrain_bulk_props = EventTermCfg(
    #    func=mdp.randomize_terrain_bulk_properties,
    #    mode="reset",
    #    params={
    #        "low": TerrainBulkPropertiesCfg(cohesion=0, friction_angle=math.radians(10)),
    #        "high": TerrainBulkPropertiesCfg(cohesion=100, friction_angle=math.radians(50)),
    #    },
    #)
    #randomize_tool_terrain_cm_params = EventTermCfg(
    #    func=mdp.randomize_contact_material_parameters,
    #    mode="reset",
    #    params={
    #        "cm_cfg": SceneEntityCfg(name="bucket_terrain_cm"),  # name from SceneCfg
    #        "low": ContactMaterialParametersCfg(
    #            friction_coefficient=(0.1, ParamDirection.BOTH_PRIMARY_AND_SECONDARY)
    #        ),
    #        "high": ContactMaterialParametersCfg(
    #            friction_coefficient=(1.0, ParamDirection.BOTH_PRIMARY_AND_SECONDARY)
    #        ),
    #    },
    #)

    reset_stone = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            # 1) Tell it which asset is the rock:
            "asset_cfg": SceneEntityCfg(name="stone"),
            # 2) Position ranges for x, y, z:
            "position_range": {
                "x": (0.0, 0.0),
                "y": (5, 5),  # no variation in y
                "z": (1.5, 1.5),  # no variation in z
            },
            # 3) Orientation ranges for roll, pitch, yaw (in radians):
            "orientation_range": {
                "roll": (0.0, 0.0),  # no roll variation
                "pitch": (0.0, 0.0),  # no pitch variation
                "yaw": (-math.pi, math.pi),  # full yaw variation
            },
        },
    )


@configclass
class KeyboardCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "Boom": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "Arm": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F5,
                key_negative=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket_rot": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left arrow'/'Right arrow' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket_tilt": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F7,
                key_negative=agxSDK.GuiEventListener.KEY_F8,
                doc="'F7'/'F8' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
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
    decimation: int = 2
    # Optional
    teleoperation: KeyboardCfg = KeyboardCfg()
    events: EventsCfg = EventsCfg()
    # commands: CommandsCfg = CommandsCfg()
