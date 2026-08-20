from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp import UniformPositionCommandCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
)
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxtasks.manipulation.lift import mdp


GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    restitution=0.0,
    friction_coefficient=0.6,
)


@configclass
class ObjectTableSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MISSING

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
    cube_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    left_finger_cube_cm: ContactMaterialCfg = MISSING
    right_finger_cube_cm: ContactMaterialCfg = MISSING


@configclass
class LiftActionCfg:
    arm_action: JointPositionActionCfg | TaskSpacePositionActionCfg | TaskSpacePoseActionCfg = MISSING
    gripper_action: BinaryJointPositionActionCfg = MISSING


@configclass
class LiftObservationsCfg:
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
class LiftCommandsCfg:
    object_goal: UniformPositionCommandCfg = UniformPositionCommandCfg(
        frame_name=MISSING,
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
        params={"asset_cfg": SceneEntityCfg("robot")},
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
class LiftTerminationsCfg:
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
class LiftEventsCfg:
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
class LiftEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    decimation: int = 2
    scene: ObjectTableSceneCfg = ObjectTableSceneCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    observations: LiftObservationsCfg = LiftObservationsCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    actions: LiftActionCfg = LiftActionCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    commands: LiftCommandsCfg = LiftCommandsCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    terminations: LiftTerminationsCfg = LiftTerminationsCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    events: LiftEventsCfg = LiftEventsCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    rewards: LiftRewardsCfg = LiftRewardsCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
    curriculums: LiftCurriculumCfg = LiftCurriculumCfg()  # pyright: ignore[reportIncompatibleVariableOverride]
