# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

import math
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import JointActionTerm, JointActionCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
    STONE_TERRAIN_CFG,
    STONE_PARTICLE_CFG,
)
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets import MeshObjectCfg
import agxcave.agxenvs.assets.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
import agxcave.agxtasks.excavator.rock_capturing.mdp as mdp
from agxcave.agxtasks.excavator.rock_capturing.rock_capturing_cfg import (
    RockCapturingEnvCfg as BaseRockCapturingEnvCfg,
)


@configclass
class RockCapturingVisionSceneCfg(InteractiveSceneCfg):

    def __post_init__(self):
        """Initialize scene and create target frame visualization"""
        super().__post_init__()
        # Frame creation will be handled in InteractiveScene after all
        # assets are loaded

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

    bucket_camera = CameraSensorCfg(
        frame_name="bucket_tip",
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
    )

    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG

    # Target position 
    target_position = (0.2, 4.0, 2.0)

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

    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from the bucket-mounted camera."""

        rgb = ObservationTermCfg(
            func=mdp.camera_rgb,
            params={"camera_cfg": SceneEntityCfg(name="bucket_camera")}
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    camera: CameraCfg = CameraCfg()


@configclass
class RockCapturingEnvCfg(BaseRockCapturingEnvCfg):
    # Override only the scene and observations to add camera
    scene: RockCapturingVisionSceneCfg = RockCapturingVisionSceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
