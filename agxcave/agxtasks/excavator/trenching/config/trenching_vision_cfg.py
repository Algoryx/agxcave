# Viktor Wiberg | viktor.wiberg@algoryx.com

import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import JointActionTerm, JointActionCfg
from agxcave.agxenvs.managers import CurriculumTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KomatsuExcavatorCfg,
)
import agxcave.agxenvs.assets.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxenvs import mdp
from agxcave.agxtasks.excavator import mdp as excavator_mdp
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    ParamDirection,
)

# Currently, these are the ones which one can parameterize
from agxcave.agxenvs.terrains.artificial_terrains_cfg import (
    AndFlatInCenterCfg,
    LoadOrGenerateAndSetSlopeCfg,
    AndSetDifficulty,
    AndChanceOfAlreadyDug,
)
from agxcave.agxenvs.sensors import HeightScannerCfg


@configclass
class TrenchingSceneCfg(InteractiveSceneCfg):
    scene_decorator = SceneDecoratorCfg(enable_shadows=False, shadow_method=1)
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KomatsuExcavatorCfg(clean_cabin=True)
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
        size=(3.0, 0.0),
        shape=(5, 1),
        debug_vis=False,
        update_terrain_heights_every="reset",
    )
    bucket_camera = CameraSensorCfg(
        origin_type="observer",
        origin_name=f"{KomatsuExcavatorCfg.plx_model_name}.Body.B1_ObserverBase",
        show_in_viewer=True,
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
        eye_relative=(0.0, 0.5, 1.0),
        center_relative=(3.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0)
    )

    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG


@configclass
class ActionCfg:
    boom = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.boom_velocity_input,
        scale=0.1,
        clip=(-1.0, 1.0),
    )
    arm = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.arm_velocity_input,
        scale=0.3,
        clip=(-1.0, 1.0),
    )
    bucket_curl = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_curl_velocity_input,
        scale=0.2,
        clip=(-1.0, 1.0),
    )
    bucket_rot: JointActionCfg | None = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_rot_velocty_input,
        scale=0.35,
        clip=(-0.9, 0.9),
    )
    bucket_tilt: JointActionCfg | None = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_tilt_velocity_input,
        scale=0.1,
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
                    f"{KomatsuExcavatorCfg.plx_model_name}.left_boom_cyl.cyl_motor",
                    f"{KomatsuExcavatorCfg.plx_model_name}.arm_cyl.cyl_motor",
                    f"{KomatsuExcavatorCfg.plx_model_name}.bucket_cyl.cyl_motor",
                    f"{KomatsuExcavatorCfg.plx_model_name}.bucket_rot_motor",
                    f"{KomatsuExcavatorCfg.plx_model_name}.left_tilt_cyl.cyl_motor",
                ],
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
        last_action = ObservationTermCfg(
            func=mdp.last_action
        )
        scanner = ObservationTermCfg(
            func=mdp.observations.height_scan,
            params={"scanner_cfg": SceneEntityCfg(name="scanner")},
        )

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both bucket-mounted and stationary cameras."""
        rgb = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="bucket_camera")}
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    images: CameraCfg = CameraCfg()
    state: PolicyCfg = PolicyCfg()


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
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                f"{KomatsuExcavatorCfg.plx_model_name}.RightBoomPrismatic": (0.05, 0.05),
                f"{KomatsuExcavatorCfg.plx_model_name}.ArmPrismatic": (-0.65, 0.15),
                f"{KomatsuExcavatorCfg.plx_model_name}.BucketPrismatic": (-0.6, -0.45),
                f"{KomatsuExcavatorCfg.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KomatsuExcavatorCfg.plx_model_name}.TiltRotHinge": (0, 0),
            },
        },
    )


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
        weight=0.2e-6,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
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
            "threshold": -0.5,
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
class TrenchingVisionEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: TrenchingSceneCfg = TrenchingSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculums: CurriculumCfg = CurriculumCfg()
    decimation: int = 1
    events: EventsCfg = EventsCfg()
