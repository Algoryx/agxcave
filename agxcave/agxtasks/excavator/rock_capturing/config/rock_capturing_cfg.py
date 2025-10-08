# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import CurriculumTermCfg
from agxcave.agxenvs.managers import JointActionTerm, JointActionCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets import MeshObjectCfg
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
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
# NOTE Use this for an operator view from the cabin
# from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import VIEWER_CABIN_CFG

import agxcave.agxenvs.assets.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxtasks.excavator import mdp


@configclass
class SceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )

    # NOTE Uncomment these to use the cabin view
    # viewer = VIEWER_CABIN_CFG
    # KOMATSU_EXCAVATOR_CFG.clean_cabin = True  # Remove windows and walls for better visibility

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
        init_state=MeshObjectCfg.InitialStateCfg(pos=(0.1, 4, 0.5)),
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

    bucket_rot: JointActionCfg = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_rot_velocty_input,
        scale=0.35,
        clip=(-0.9, 0.9),
    )
    bucket_tilt: JointActionCfg = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_tilt_velocity_input,
        scale=0.1,
    )


@configclass
class ObservationsCfg:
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
        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = True

    policy: RockPolicyCfg = RockPolicyCfg()


@configclass
class TerminationsCfg:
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
        },
    )

    stone_x_distance_termination = TerminationTermCfg(
        func=mdp.stone_x_distance_termination,
        time_out=False,
        params={
            "stone_cfg": SceneEntityCfg("stone"),
            "x_distance_threshold": 0.7,  # Terminate if stone moves more than 0.5 units away on x-axis
        },
    )


@configclass
class EventsCfg:
    randomize_attachment = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightBoomPrismatic": (0.05, 0.05),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.ArmPrismatic": (-0.65, 0.15),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.BucketPrismatic": (-0.6, -0.45),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.TiltRotHinge": (0, 0),
            },
            "limit_range": {
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightBoomPrismatic": (0.05, 0.125),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.ArmPrismatic": (0.3, 0.5),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.BucketPrismatic": (-0.2, -0.2),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.TiltRotHinge": (0, 0),
            },
        },
    )
    reset_stone = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            # Tell it which asset is the rock:
            "asset_cfg": SceneEntityCfg(name="stone"),
            # Position ranges for x, y, z:
            "position_range": {
                "x": (0.1, 0.1),
                "y": (4, 4),  # no variation in y
                "z": (0.5, 0.5),  # no variation in z
            },
            "limit_range": {
                "x": (0.1, 0.1),
                "y": (2.5, 6.5),  # wide final variation
                "z": (0.5, 0.5),  # wide final variation
            },
            # Orientation ranges for roll, pitch, yaw (in radians):
            "orientation_range": {
                "roll": (0.0, 0.0),  # no roll variation
                "pitch": (0.0, 0.0),  # no pitch variation
                "yaw": (0, 0),  # full yaw variation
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
        },
    )

    too_deep_penalty = RewardTermCfg(
        func=mdp.too_deep_penalty,
        # Increase penalty
        weight=-10,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "depth_threshold": -0.8,
        },
    )

    chassis_stability_penalty = RewardTermCfg(
        func=mdp.chassis_stability_penalty,
        # Significantly increase penalty for instability
        weight=-20,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "min_threshold": 0.087,
        },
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
        },
    )
    smooth_movement = RewardTermCfg(
        func=mdp.smooth_control_reward,
        # Increase reward for smooth actions
        weight=0.2,
        params={},
    )

    energy_regularization = RewardTermCfg(
        func=mdp.energy_regularization_penalty,
        # Penalty for high energy usage
        weight=-0.5,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    bucket_orientation = RewardTermCfg(
        func=mdp.bucket_orientation_reward,
        weight=2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_configs": {
                "bucket_rot_motor": 0.0,  # Desired rotation
                "bucket_cyl.cyl_motor": -0.55,  # Desired curl
            },
        },
    )


@configclass
class RockCurriculumCfg:
    smooth_movement_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "smooth_movement",
            "weight": 2.0,  # Increase reward for smooth actions
            "num_steps": 150_000,
        },
    )

    energy_regularization_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "energy_regularization",
            "weight": -0.1,  # Increase reward for smooth actions
            "num_steps": 150_000,
        },
    )

    energy_regularization_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "energy_regularization",
            "weight": -0.1,  # Increase reward for smooth actions
            "num_steps": 150_000,
        },
    )

    # Excavator position curriculum - starts with excavator in easier joint positions
    excavator_position = CurriculumTermCfg(
        func=mdp.ExcavatorPositionCurriculum,
        params={
            "start_steps_per_env": 40_000,
            "end_steps_per_env": 200_000,
        },
    )
    # Rock position curriculum - starts with rocks in easier positions
    rock_position = CurriculumTermCfg(
        func=mdp.RockPositionCurriculum,
        params={
            "start_steps_per_env": 150_000,
            "end_steps_per_env": 300_000,
        },
    )


@configclass
class RockCapturingEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    # override only those we altered
    scene: SceneCfg = SceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionCfg = ActionCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RockRewardsCfg = RockRewardsCfg()
    curriculums: RockCurriculumCfg = RockCurriculumCfg()
    decimation: int = 1
