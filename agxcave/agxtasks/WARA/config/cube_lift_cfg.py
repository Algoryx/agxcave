from pathlib import Path

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_SCHUNK_EGU_60_CFG
from agxcave.agxenvs.assets.openplx_cfg import OpenPLXLoadCfg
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
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxtasks.manipulation.lift import mdp

GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    restitution=0.0,
    friction_coefficient=0.6,
    damping=2 / 100,
    youngs_modulus=3.0e10,
)

GOFA_ARM_JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

GOFA_ARM_DEFAULTS = {
    joint_name: GOFA_SCHUNK_EGU_60_CFG.init_state.joint_pos[joint_name] for joint_name in GOFA_ARM_JOINTS
}

FINGER_MATERIAL_NAME = "SchunkEGU60.GripperMaterial"
FINGER_JOINT_NAME = "tool.finger_joint_1"


@configclass
class ObjectTableSceneCfg(InteractiveSceneCfg):
    # ----- Assets ------
    robot: ArticulationCfg = GOFA_SCHUNK_EGU_60_CFG

    table = BoxRigidBodyCfg(
        name="table",
        size=(0.91, 1.28, 1.0),
        material_name="TableMaterial",
        color=(0.3, 0.3, 0.3),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0.3439, 0.0, -0.503),
            rot=(0.0, 0.0, 0.70710678, 0.70710678),
        ),
    )

    cube = BoxRigidBodyCfg(
        name="cube",
        size=(0.048, 0.048, 0.048),
        material_name="BoxMaterial",
        density=1000.0,
        color=(0.8, 0.2, 0.2),
        cm_frame_visual=True,
        motion_control="dynamics",
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.055),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # ----- Contact Materials -----
    box_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
            damping=2 / 100,
        ),
        friction_model=FrictionModelCfg(),
    )
    finger_box_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    finger_table_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name=FINGER_MATERIAL_NAME),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )

    # ---- Visuals ----
    skybox_path = Path(__file__).resolve().parents[1] / "volvo_workshop"
    scene_decorator = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name="workshop_",
            directory=skybox_path,
            file_type=".png",
            size=500,
        ),
        enable_logo=True,
        enable_shader_state=False,
    )
    viewer = ViewerCfg(
        eye=(-0.1629, 2.0104, 0.4636),
        center=(0.3754, -0.0898, 0.3373),
        up=(0, 0, 1),
    )


@configclass
class ObjectTableCameraSceneCfg(ObjectTableSceneCfg):
    """Add cameras to the scene."""

    fixed_camera_behind = CameraSensorCfg(
        origin_type="body",
        origin_name=f"{GOFA_SCHUNK_EGU_60_CFG.model_name}.{GOFA_SCHUNK_EGU_60_CFG.reference_body_name}",
        show_in_viewer=False,
        width=244,
        height=244,
        fovy=60.0,
        near=0.1,
        far=600.0,
        depth_camera=False,
        eye_relative=(0.0629, -0.1673, 1.2),
        center_relative=(0.4013, -0.0227, 0.5440),
        up=(0.9071, 0.2053, 0.3674),
    )

    fixed_camera_front = CameraSensorCfg(
        origin_type="body",
        origin_name=f"{GOFA_SCHUNK_EGU_60_CFG.model_name}.{GOFA_SCHUNK_EGU_60_CFG.reference_body_name}",
        show_in_viewer=False,
        width=244,
        height=244,
        fovy=70.0,
        near=0.1,
        far=600.0,
        depth_camera=False,
        eye_relative=(1.4, 0, 0.3),
        center_relative=(0.3433, 0, 0.3486),
        up=(0.0272, 0.0164, 0.9995),
    )

    wrist_mounted_camera = CameraSensorCfg(
        origin_type="observer",
        origin_name=f"{GOFA_SCHUNK_EGU_60_CFG.model_name}.{GOFA_SCHUNK_EGU_60_CFG.ee_frame_name}",
        show_in_viewer=True,
        width=244,
        height=244,
        fovy=80.0,
        near=0.001,
        far=600.0,
        depth_camera=False,
        eye_relative=(0.0, 0.0, 0.0),
        center_relative=(0.0, 0.0, -1.0),
        up=(0.0, 1.0, 0.0),
    )


@configclass
class CameraObservationsCfg:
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
                "object_cfg": SceneEntityCfg("cube"),
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True

    images: CameraCfg = CameraCfg()
    state: StateCfg = StateCfg()
    environment_state: EnvironmentStateCfg = EnvironmentStateCfg()


@configclass
class PolicyObservationsCfg:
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
                "object_cfg": SceneEntityCfg("cube"),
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
class EventsCfg:
    """This class decides what should happen att environment reset."""

    reset_cube_position = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "position_range": {
                "x": (0.4, 0.6),
                "y": (-0.25, 0.25),
                "z": (0.055, 0.055),
            },
        },
    )


@configclass
class LiftCommandsCfg:
    object_goal: UniformPositionCommandCfg = UniformPositionCommandCfg(
        frame_name=(f"{GOFA_SCHUNK_EGU_60_CFG.model_name}.{GOFA_SCHUNK_EGU_60_CFG.ee_frame_name}"),
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        reached_threshold=0.04,
        position_range={
            "x": (0.40, 0.60),
            "y": (-0.25, 0.25),
            "z": (0.25, 0.50),
        },
    )


@configclass
class TerminationsCfg:
    object_dropping = TerminationTermCfg(
        func=mdp.object_dropping,
        time_out=False,
        params={"minimum_height": -0.05, "object_cfg": SceneEntityCfg("cube")},
    )

    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 250},
    )


@configclass
class GoFaActionCfg:
    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=GOFA_ARM_JOINTS,
        scale=0.5,
        offset=GOFA_ARM_DEFAULTS,
        action_bounds=(-100, 100),
    )
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=(FINGER_JOINT_NAME,),
        open_command={FINGER_JOINT_NAME: 0.06},
        close_command={FINGER_JOINT_NAME: 0.0},
    )


@configclass
class LiftRewardsCfg:
    reaching_object = RewardTermCfg(
        func=mdp.object_ee_distance,
        weight=1.0,
        params={
            "std": 0.1,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )

    lifting_object = RewardTermCfg(
        func=mdp.object_is_lifted,
        weight=15.0,
        params={"minimal_height": 0.04, "object_cfg": SceneEntityCfg("cube")},
    )

    tracking_goal_coarse = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": 0.04,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("cube"),
        },
    )

    tracking_goal_fine = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": 0.04,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("cube"),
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
class LiftCurriculumCfg:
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
class WaraCubeLiftEnvBasicEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    decimation: int = 2
    commands: LiftCommandsCfg = LiftCommandsCfg()
    curriculums: LiftCurriculumCfg = LiftCurriculumCfg()
    actions: GoFaActionCfg = GoFaActionCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: LiftRewardsCfg = LiftRewardsCfg()
    scene: ObjectTableSceneCfg = MISSING
    observations = MISSING


@configclass
class WaraCubeLiftEnvSimpleEnvCfg(WaraCubeLiftEnvBasicEnvCfg):
    def __post_init__(self):
        self.scene = ObjectTableSceneCfg()
        self.observations = PolicyObservationsCfg()


@configclass
class WaraCubeLiftCamerasEnvCfg(WaraCubeLiftEnvBasicEnvCfg):
    def __post_init__(self):
        self.scene = ObjectTableCameraSceneCfg()
        self.observations = CameraObservationsCfg()
