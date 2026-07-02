from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg

# Add CurriculumTermCfg to your existing managers import
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
    CurriculumTermCfg,
)

# Add the new command configuration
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
from agxcave.agxenvs.assets.Franka.franka_cfg import FRANKA_PANDA_CFG
from agxcave.agxtasks.Franka import mdp

from agxcave.agxenvs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    BinaryJointPositionActionCfg,
)
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg


FRANKA_ARM_JOINTS = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

FRANKA_ARM_DEFAULTS = {
    joint_name: FRANKA_PANDA_CFG.init_state.joint_pos[joint_name] for joint_name in FRANKA_ARM_JOINTS
}

CUBE_TABLE_CM = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
    entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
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
    entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
    entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
    mode="create",
    parameters=GRIPPER_CM_PARAMS,
    friction_model=FrictionModelCfg(),
)
RIGHT_FINGER_CUBE_CM = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
    entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
    mode="create",
    parameters=GRIPPER_CM_PARAMS,
    friction_model=FrictionModelCfg(),
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot = FRANKA_PANDA_CFG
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
    # contact materials
    cube_table_cm = CUBE_TABLE_CM
    left_finger_cube_cm = LEFT_FINGER_CUBE_CM
    right_finger_cube_cm = RIGHT_FINGER_CUBE_CM

    # scene_decorator = SceneDecoratorCfg(rewards_to_screen=True)


@configclass
class ActionCfg:
    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=FRANKA_ARM_JOINTS,
        scale=0.5,
        offset=FRANKA_ARM_DEFAULTS,
        action_bounds=(-100, 100),
    )

    # Because of the mimic controller, we only need one finger
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=("panda_finger_joint1",),
        open_command={"panda_finger_joint1": 0.04},
        close_command={"panda_finger_joint1": 0.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "joint_names": FRANKA_PANDA_CFG.joint_names,
            },
        )
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "joint_names": FRANKA_PANDA_CFG.joint_names,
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
        frame_name=f"{FRANKA_PANDA_CFG.model_name}.{FRANKA_PANDA_CFG.ee_frame_name}",
        resampling_time_range=(
            5.0,
            5.0,
        ),  # Match Isaac Lab: one goal per 5-second episode
        debug_vis=True,
        reached_threshold=0.04,  # Considered "success" if the cube gets within 4cm
        # Isaac uses position in robot base, and we use the world.
        # However, for the panda with base frame aligned with the world this does not matter.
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
        weight=-1.0e-4,  # Weak start
    )

    joint_vel_penalty = RewardTermCfg(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class CurriculumCfg:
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
            "position_range": {
                "x": (0.4, 0.6),
                "y": (-0.25, 0.25),
                "z": (0.055, 0.055),
            },
        },
    )


@configclass
class FrankaCubeLiftEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    decimation: int = 2
    scene: SceneCfg = SceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionCfg = ActionCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    curriculums: CurriculumCfg = CurriculumCfg()
