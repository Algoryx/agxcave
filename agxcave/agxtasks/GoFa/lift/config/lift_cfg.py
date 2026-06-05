from pathlib import Path
from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
    CurriculumTermCfg,
)
from agxcave.agxenvs.mdp import UniformPositionCommandCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    AssetMaterialRef,
)
from agxcave.agxenvs.assets import AssetCollectionCfg, build_asset_copies_in_region
from agxcave.agxenvs.assets.GoFa import ARM_JOINT_NAMES, GOFA_CFG, GRIPPER_JOINT_NAME
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets.openplx_rigid_body_cfg import OpenPlxRigidBodyCfg
from agxcave.agxtasks.Franka import mdp
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointEffortActionCfg,
    BinaryJointPositionActionCfg,
    BinaryJointVelocityActionCfg,
    JointEffortActionCfg,
    JointPositionActionCfg,
    JointVelocityActionCfg,
)
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg


def _make_gofa_lift_cfg(control_mode: str):
    cfg = GOFA_CFG.copy()
    cfg.configure(control_mode=control_mode, tool_version="wide_gap_parallel_gripper")
    return cfg


GOFA_POSITION_LIFT_CFG = _make_gofa_lift_cfg("position")
GOFA_VELOCITY_LIFT_CFG = _make_gofa_lift_cfg("velocity")
GOFA_TORQUE_LIFT_CFG = _make_gofa_lift_cfg("torque")
PartVariant = Literal["part_a_002", "part_b", "part_c"]
SELECTED_PART: PartVariant = "part_a_002"
PART_COLLECTION_COUNT = 9
PART_REGION = {
    "x": (0.4, 0.6),
    "y": (-0.25, 0.25),
    "z": (0.055, 0.055),
}

GOFA_ARM_DEFAULTS = {
    joint_name: GOFA_POSITION_LIFT_CFG.init_state.joint_pos[joint_name] for joint_name in ARM_JOINT_NAMES
}
GOFA_ALL_JOINTS = GOFA_POSITION_LIFT_CFG.joint_names
WARA_PARTS_ASSET_DIR = Path(__file__).resolve().parents[4] / "agxenvs" / "assets" / "wara_parts"
PART_CONFIGS: dict[PartVariant, dict[str, object]] = {
    "part_a_002": {
        "dir_name": "part_a.002",
        "model_path": "part_a.002.openplx",
        "bundle_name": "part_a_002",
        "plx_model_name": "part_a_002",
        "body_name": "part_a_002",
        "spawn_pos": (0.5, 0.0, 0.036),
    },
    "part_b": {
        "dir_name": "part_b",
        "model_path": "part_b.openplx",
        "bundle_name": "part_b",
        "plx_model_name": "part_b",
        "body_name": "part_b",
        "spawn_pos": (0.5, 0.0, 0.055),
    },
    "part_c": {
        "dir_name": "part_c",
        "model_path": "part_c.openplx",
        "bundle_name": "part_c",
        "plx_model_name": "part_c",
        "body_name": "part_c",
        "spawn_pos": (0.5, 0.0, 0.11),
    },
}
PART_CFG = PART_CONFIGS[SELECTED_PART]
PART_ASSET_DIR = WARA_PARTS_ASSET_DIR / str(PART_CFG["dir_name"])
PART_MODEL_PATH = PART_ASSET_DIR / str(PART_CFG["model_path"])
PART_OBJECT_CFG = OpenPlxRigidBodyCfg(
    plx_cfg=OpenplxCfg(
        bundle_name=str(PART_CFG["bundle_name"]),
        model_path=PART_MODEL_PATH,
        signal_interface_name="",
    ),
    plx_model_name=str(PART_CFG["plx_model_name"]),
    body_name=str(PART_CFG["body_name"]),
)
CUBE_TABLE_CM = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="cube"),
    entity2=AssetMaterialRef(asset_name="table"),
    mode="create",
    parameters=ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient=1.0,
    ),
    friction_model=FrictionModelCfg(),
)
GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    restitution=0.0,
    friction_coefficient=0.6,
)
LEFT_FINGER_CUBE_CM = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="left_finger"),
    entity2=AssetMaterialRef(asset_name="cube"),
    mode="create",
    parameters=GRIPPER_CM_PARAMS,
    friction_model=FrictionModelCfg(),
)
RIGHT_FINGER_CUBE_CM = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="right_finger"),
    entity2=AssetMaterialRef(asset_name="cube"),
    mode="create",
    parameters=GRIPPER_CM_PARAMS,
    friction_model=FrictionModelCfg(),
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot = GOFA_POSITION_LIFT_CFG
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
    cube = OpenPlxRigidBodyCfg(
        name="cube",
        plx_cfg=PART_OBJECT_CFG.plx_cfg.copy(),
        plx_model_name=PART_OBJECT_CFG.plx_model_name,
        body_name=PART_OBJECT_CFG.body_name,
        init_state=OpenPlxRigidBodyCfg.InitialStateCfg(
            pos=tuple(PART_CFG["spawn_pos"]),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )
    parts = AssetCollectionCfg(
        assets=build_asset_copies_in_region(
            PART_OBJECT_CFG,
            PART_COLLECTION_COUNT,
            name_prefix="part",
            position_range=PART_REGION,
            orientation_range={"yaw": (-3.141592653589793, 3.141592653589793)},
        )
    )
    cube_table_cm = CUBE_TABLE_CM
    left_finger_cube_cm = LEFT_FINGER_CUBE_CM
    right_finger_cube_cm = RIGHT_FINGER_CUBE_CM


@configclass
class VelocitySceneCfg(SceneCfg):
    robot = GOFA_VELOCITY_LIFT_CFG


@configclass
class TorqueSceneCfg(SceneCfg):
    robot = GOFA_TORQUE_LIFT_CFG


@configclass
class PositionActionCfg:
    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        scale=0.5,
        offset=GOFA_ARM_DEFAULTS,
    )
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=(GRIPPER_JOINT_NAME,),
        open_command={GRIPPER_JOINT_NAME: 0.02},
        close_command={GRIPPER_JOINT_NAME: 0.0},
    )


@configclass
class VelocityActionCfg:
    arm_action = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        scale=1.0,
    )
    gripper_action = BinaryJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(GRIPPER_JOINT_NAME,),
        open_command={GRIPPER_JOINT_NAME: 0.05},
        close_command={GRIPPER_JOINT_NAME: -0.05},
    )


@configclass
class TorqueActionCfg:
    arm_action = JointEffortActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        scale=20.0,
    )
    gripper_action = BinaryJointEffortActionCfg(
        asset_name="robot",
        joint_names=(GRIPPER_JOINT_NAME,),
        open_command={GRIPPER_JOINT_NAME: 20.0},
        close_command={GRIPPER_JOINT_NAME: -20.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "joint_names": GOFA_ALL_JOINTS,
            },
        )
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "joint_names": GOFA_ALL_JOINTS,
            },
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
class CommandsCfg:
    object_goal = UniformPositionCommandCfg(
        frame_name="ee_frame",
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
class RewardsCfg:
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
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "joint_names": ARM_JOINT_NAMES,
        },
    )


@configclass
class CurriculumCfg:
    action_rate_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate",
            "weight": -1e-1,
            "num_steps": 921_600,
        },
    )
    joint_vel_penalty_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "joint_vel_penalty",
            "weight": -1e-1,
            "num_steps": 921_600,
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
class EventsCfg:
    reset_cube_position = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "position_range": PART_REGION,
        },
    )
    reset_parts_position = EventTermCfg(
        func=mdp.reset_collection_asset_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("parts"),
            "position_range": PART_REGION,
            "orientation_range": {"yaw": (-3.141592653589793, 3.141592653589793)},
        },
    )


@configclass
class GoFaCubeLiftEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    decimation: int = 2
    scene: SceneCfg = SceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: PositionActionCfg = PositionActionCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    curriculums: CurriculumCfg = CurriculumCfg()


@configclass
class GoFaCubeLiftPositionEnvCfg(GoFaCubeLiftEnvCfg):
    scene: SceneCfg = SceneCfg()
    actions: PositionActionCfg = PositionActionCfg()


@configclass
class GoFaCubeLiftVelocityEnvCfg(GoFaCubeLiftEnvCfg):
    scene: VelocitySceneCfg = VelocitySceneCfg()
    actions: VelocityActionCfg = VelocityActionCfg()


@configclass
class GoFaCubeLiftTorqueEnvCfg(GoFaCubeLiftEnvCfg):
    scene: TorqueSceneCfg = TorqueSceneCfg()
    actions: TorqueActionCfg = TorqueActionCfg()
