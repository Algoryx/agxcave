import math
from pathlib import Path
from typing import cast

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets import ArticulationCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.GoFa.gofa import (
    GOFA_12_WARA_SCHUNK_EGU_60_CFG,
    GOFA_ARM_JOINTS,
    GOFA_WARA_DEFAULT_JOINT_POSITIONS,
)
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.action_manager import ActionTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp import UniformPositionCommandCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
)
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.scene.scene_decorator_cfg import RectangularLightCfg, SceneDecoratorCfg
from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxtasks.manipulation.lift import mdp

GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    restitution=0.0,
    friction_coefficient=1.0,
)

WARA_ASSETS_DIR = Path(__file__).resolve().parents[3] / "agxenvs/assets/wara_assets"
SKYBOX_DIR = Path(__file__).resolve().parents[1] / "volvo_workshop"

GOFA_ARM_DEFAULTS = {joint_name: GOFA_WARA_DEFAULT_JOINT_POSITIONS[joint_name] for joint_name in GOFA_ARM_JOINTS}

FINGER_MATERIAL_NAME = "SchunkEGU60.GripperMaterial"
FINGER_JOINT_NAME = "tool.finger_joint_1"

SICK_CAMERA_RESOLUTION = (309, 258)
"""Actual resolution of SICK PLB-521/522 is 8 times larger: 2472x2064."""
SICK_CAMERA_VERTICAL_FOV = 50.46

D405_CAMERA_RESOLUTION = (512, 288)
"""Actual resolution of RealSense D405 is 2.5 times larger: 1280x720."""
D405_CAMERA_VERTICAL_FOV = 58.0


@configclass
class LiftPartSceneCfg(InteractiveSceneCfg):
    # ----- Assets ------
    robot: ArticulationCfg = GOFA_12_WARA_SCHUNK_EGU_60_CFG

    floor = OpenPlxRigidBodyCfg(
        name="floor",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None, model_path=WARA_ASSETS_DIR / "workshop/workshop.openplx", model_name="WorkshopFloor"
        ),
        body_name="floor",
        material_name="FloorMaterial",
        motion_control="static",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -1.003)),
    )

    table = BoxRigidBodyCfg(
        name="table",
        size=(1.0, 1.8, 1.0),
        material_name="TableMaterial",
        color=(0.3, 0.3, 0.3),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0.3439, 0.0, -0.503),
            rot=(0.0, 0.0, 0.70710678, 0.70710678),
        ),
    )

    part_f = OpenPlxRigidBodyCfg(
        name="part_f",
        plx_cfg=OpenPLXLoadCfg(
            namespace=None, model_path=WARA_ASSETS_DIR / "part_f.001/part_f.001.openplx", model_name="part_f_001"
        ),
        body_name="part_f_001",
        material_name="HardPlasticMaterial",
        motion_control="dynamics",
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=(0.6, 0.0, 0.15),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # ----- Contact Materials -----
    hard_plastic_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="part_f", material_name="HardPlasticMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.8,
        ),
        friction_model=FrictionModelCfg(),
    )
    finger_hard_plastic_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="part_f", material_name="HardPlasticMaterial"),
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    # ----- Cameras (aspect ratio, and FOV based on SICK PLB-521/522 and RealSense D405) ------
    fixed_camera_behind = CameraSensorCfg(
        origin_type="body",
        origin_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(
            GOFA_12_WARA_SCHUNK_EGU_60_CFG.reference_body_name
        ),
        show_in_viewer=False,
        width=SICK_CAMERA_RESOLUTION[0],
        height=SICK_CAMERA_RESOLUTION[1],
        fovy=SICK_CAMERA_VERTICAL_FOV,
        near=0.1,
        far=600.0,
        depth_camera=False,
        eye_relative=(0.0629, -0.1673, 1.2),
        center_relative=(0.4013, -0.0227, 0.5440),
        up=(0.9071, 0.2053, 0.3674),
    )

    fixed_camera_front = CameraSensorCfg(
        origin_type="body",
        origin_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(
            GOFA_12_WARA_SCHUNK_EGU_60_CFG.reference_body_name
        ),
        show_in_viewer=False,
        width=SICK_CAMERA_RESOLUTION[0],
        height=SICK_CAMERA_RESOLUTION[1],
        fovy=SICK_CAMERA_VERTICAL_FOV,
        near=0.1,
        far=600.0,
        depth_camera=False,
        eye_relative=(1.4, 0, 0.3),
        center_relative=(0.3433, 0, 0.3486),
        up=(0.0272, 0.0164, 0.9995),
    )

    wrist_mounted_camera = CameraSensorCfg(
        origin_type="observer",
        origin_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name("tool.gripper_house.wrist_camera_frame"),
        show_in_viewer=True,
        width=D405_CAMERA_RESOLUTION[0],
        height=D405_CAMERA_RESOLUTION[1],
        fovy=D405_CAMERA_VERTICAL_FOV,
        near=0.001,
        far=600.0,
        depth_camera=False,
        eye_relative=(0.0, 0.0, 0.0),
        center_relative=(0.0, 0.0, 1.0),
        up=(0.0, -1.0, 0.0),
    )

    # ---- Visuals ----
    scene_decorator = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name="workshop_equirect",
            directory=SKYBOX_DIR,
            file_type=".jpg",
            size=500,
        ),
        enable_logo=True,
        # Broad ceiling fixtures and room fill, with only a weak directional key.
        sun_color=(1.0, 1.0, 1.0, 1.0),
        sun_direction=(-0.15, 0.15, 1.0),
        sun_intensity=0.35,
        environment_map_intensity=1.75,
        rectangular_lights={
            "ceiling_key": RectangularLightCfg(position=(0.3, 0.5, 2.5), width=1.2, height=0.5, intensity=10.0),
            "ceiling_fill": RectangularLightCfg(position=(0.8, -0.7, 2.7), width=1.4, height=0.5, intensity=6.0),
        },
        enable_bloom=False,
        enable_fog=False,
        enable_ssgi=True,
        # Screen-space reflections shimmer on the rack's thin metal tubes.
        enable_ssr=False,
        shadow_map_resolution=2048,
    )
    viewer = ViewerCfg(
        eye=(-0.1629, 2.0104, 0.4636),
        center=(0.3754, -0.0898, 0.3373),
        up=(0, 0, 1),
    )


@configclass
class ObservationsCfg(ConfigBase):
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both ee-mounted and stationary cameras."""

        wrist_camera = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="wrist_mounted_camera")}
        )
        fixed_camera_behind = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="fixed_camera_behind")}
        )
        fixed_camera_front = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="fixed_camera_front")}
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    @configclass
    class StateCfg(ObservationGroupCfg):
        """State observations from the robot (proprioceptive observations, etc.)"""

        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class EnvironmentStateCfg(ObservationGroupCfg):
        """Additional state observations from the environment."""

        object_position = ObservationTermCfg(
            func=mdp.object_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_f"),
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True

    images: CameraCfg = CameraCfg()
    state: StateCfg = StateCfg()
    environment_state: EnvironmentStateCfg = EnvironmentStateCfg()


@configclass
class PolicyObservationsCfg(ConfigBase):
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        object_position = ObservationTermCfg(
            func=mdp.object_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_f"),
            },
        )
        object_rotation = ObservationTermCfg(
            func=mdp.object_rotation_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("part_f"),
            },
        )
        target_object_position = ObservationTermCfg(
            func=mdp.goal_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "command_name": "object_goal",
            },
        )
        actions = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg(ConfigBase):
    """This class decides what should happen att environment reset."""

    reset_cube_position = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("part_f"),
            "position_range": {
                "x": (0.5, 1.0),
                "y": (-0.25, 0.25),
                "z": (0.15, 0.15),
            },
            "orientation_range": {"roll": (0, 0), "pitch": (0, 0), "yaw": (-math.pi, math.pi)},
        },
    )


@configclass
class TerminationsCfg(ConfigBase):
    object_dropping = TerminationTermCfg(
        func=mdp.object_dropping,
        time_out=False,
        params={"minimum_height": -0.05, "object_cfg": SceneEntityCfg("part_f")},
    )

    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 250},
    )


@configclass
class GoFaActionCfg(ConfigBase):
    arm_action: ActionTermCfg = MISSING
    gripper_action: BinaryJointPositionActionCfg = MISSING


@configclass
class LiftCommandsCfg(ConfigBase):
    object_goal: UniformPositionCommandCfg = UniformPositionCommandCfg(
        frame_name=GOFA_12_WARA_SCHUNK_EGU_60_CFG.plx_cfg.get_full_name(
            cast(str, GOFA_12_WARA_SCHUNK_EGU_60_CFG.ee_frame_name)
        ),
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        reached_threshold=0.04,
        position_range={
            "x": (0.5, 1.0),
            "y": (-0.25, 0.25),
            "z": (0.25, 0.50),
        },
    )


@configclass
class RewardsCfg(ConfigBase):
    reaching_object = RewardTermCfg(
        func=mdp.object_ee_distance,
        weight=1.0,
        params={
            "std": 0.1,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("part_f"),
        },
    )

    lifting_object = RewardTermCfg(
        func=mdp.object_is_lifted,
        weight=15.0,
        params={"minimal_height": 0.16, "object_cfg": SceneEntityCfg("part_f")},
    )

    tracking_goal_coarse = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": 0.16,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("part_f"),
        },
    )

    tracking_goal_fine = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": 0.16,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("part_f"),
        },
    )

    action_rate = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-1.0e-4,
    )

    joint_vel_penalty = RewardTermCfg(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot"), "joint_names": GOFA_ARM_JOINTS},
    )


@configclass
class LiftCurriculumCfg(ConfigBase):
    action_rate_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate",
            "weight": -1e-1,
            "num_steps": 625_000,
        },
    )

    joint_vel_penalty_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "joint_vel_penalty",
            "weight": -1e-1,
            "num_steps": 625_000,
        },
    )


@configclass
class WaraBasicEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    decimation: int = 2
    commands: LiftCommandsCfg = LiftCommandsCfg()
    curriculums: LiftCurriculumCfg = LiftCurriculumCfg()
    scene: LiftPartSceneCfg = LiftPartSceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: GoFaActionCfg = GoFaActionCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()


@configclass
class JointSpaceActionEnv(WaraBasicEnvCfg):
    def __post_init__(self):
        self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=GOFA_ARM_JOINTS,
            scale=0.5,
            offset=GOFA_ARM_DEFAULTS,
            action_bounds=(-100, 100),
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=(FINGER_JOINT_NAME,),
            open_command={FINGER_JOINT_NAME: 0.06},
            close_command={FINGER_JOINT_NAME: 0.0},
        )


@configclass
class TaskSpaceActionEnv(WaraBasicEnvCfg):
    def __post_init__(self):
        self.actions.arm_action = TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            action_bounds=(-0.1, 0.1),
            use_relative_targets=True,
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=(FINGER_JOINT_NAME,),
            open_command={FINGER_JOINT_NAME: 0.06},
            close_command={FINGER_JOINT_NAME: 0.0},
        )


@configclass
class LiftPartPolicyEnv(JointSpaceActionEnv):
    observations: PolicyObservationsCfg = PolicyObservationsCfg()
