import numpy as np

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs import mdp
from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg, PolynomialJointMappingCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import (
    FORWARDER_GRAPPLE_LOG_CFG,
    FORWARDER_TIRE_TERRAIN_CFG,
    KomatsuForwarderCfg,
)
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LOG_LOG_CM_PARAMS, LogPileCfg, WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BoomTipVelocityActionCfg,
    JointVelocityActionCfg,
    TaskSpaceLinearVelocityActionCfg,
)
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import VelocityDifferentialIKMethodCfg
from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.terrains import DeformableTerrainCfg

from .contact_material_cfg import LOG_TERRAIN_CFG


@configclass
class LogGraspingSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(1, -30, 15),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(
        enable_shaders=False,
        actions_to_screen=True,
        observations_to_screen=True,
    )

    robot = KomatsuForwarderCfg(
        joint_names=(
            "slew_hinge_joint",
            "boom_prismatic_joint",
            "stick_prismatic_joint",
            "extension_prismatic_joint",
            "grapple_grip_hinge_joint",
            "grapple_rotate_hinge_joint",
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0),
            joint_pos={
                "slew_hinge_joint": -1.5,
                "boom_prismatic_joint": 0.442,
                "stick_prismatic_joint": -0.393,
            },
        ),
    )
    reset_relaxation = ResetRelaxationCfg(
        max_steps=300,
        stable_steps=2,
        log_every_n_steps=30,
    )
    terrain = DeformableTerrainCfg(
        terrain_material="dirt_1",
        element_size=0.2,
        render_heights=False,
        render_compaction=True,
    )
    tire_terrain_cm = FORWARDER_TIRE_TERRAIN_CFG
    log_pile = LogPileCfg(
        num_logs=11,
        position=(-1, -6, 0),
        sigma_pos=0.1,
        sigma_rot=np.deg2rad(0),
        wood_log_cfg=WoodLogCfg(class_type=MultiSquareLog, diameter=0.4, length=5.5),
    )
    log_log_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="log_pile", material_name="LogMaterial"),
        entity2=AssetMaterialRef(asset_name="log_pile", material_name="LogMaterial"),
        mode="create",
        parameters=LOG_LOG_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )

    log_terrain_cm = LOG_TERRAIN_CFG
    grapple_log_cm = FORWARDER_GRAPPLE_LOG_CFG


@configclass
class ActionCfg(ConfigBase):
    joint_actions = JointVelocityActionCfg(
        asset_name="robot",
        scale={
            "slew_hinge_joint": 0.5,
            "boom_prismatic_joint": 0.2,
            "stick_prismatic_joint": 0.2,
            "extension_prismatic_joint": 0.8,
            "grapple_grip_hinge_joint": 0.8,
            "grapple_rotate_hinge_joint": 0.5,
        },
    )


@configclass
class TaskSpaceActionCfg:
    task_space_actions = TaskSpaceLinearVelocityActionCfg(
        asset_name="robot",
        chain_name="crane_tip",
        action_bounds=(-1, 1),
        scale=(1, 1, 1),
        method=VelocityDifferentialIKMethodCfg(task_space_components=("linear",)),
    )
    gripper_actions = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "grapple_grip_hinge_joint",
            "grapple_rotate_hinge_joint",
        ),
        scale={
            "grapple_grip_hinge_joint": 0.8,
            "grapple_rotate_hinge_joint": 0.5,
        },
    )


# TODO
@configclass
class GraspingRewardsCfg(ConfigBase):
    dummy = RewardTermCfg(
        func=mdp.dummy_reward,
        weight=1.0,
    )


@configclass
class GraspingObservationsCfg(ConfigBase):
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_angles = ObservationTermCfg(
            func=mdp.signal_values,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "signal_names": [
                    "slew_angle",
                    "boom_cylinder_pos",
                    "stick_cylinder_pos",
                    "extension_pos",
                    "grapple_angle",
                    "grapple_rot_angle",
                ],
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg(ConfigBase):
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )


@configclass
class LogGraspingEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: LogGraspingSceneCfg = LogGraspingSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: GraspingRewardsCfg = GraspingRewardsCfg()
    observations: GraspingObservationsCfg = GraspingObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10


@configclass
class LogGraspingTaskSpaceEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: LogGraspingSceneCfg = LogGraspingSceneCfg()
    actions: TaskSpaceActionCfg = TaskSpaceActionCfg()
    rewards: GraspingRewardsCfg = GraspingRewardsCfg()
    observations: GraspingObservationsCfg = GraspingObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10

    def __post_init__(self):
        robot = self.scene.robot
        robot.joint_names += ("boom_hinge_joint", "stick_hinge_joint")
        robot.joint_mappings = {
            "boom_hinge_joint": PolynomialJointMappingCfg(
                actuator_joint="boom_prismatic_joint",
                coefficients=(
                    5.50939443568e-05,
                    -0.29388785953,
                    0.229119835151,
                    0.135831496282,
                    0.0242176983669,
                    0.00183490957967,
                ),
            ),
            "stick_hinge_joint": PolynomialJointMappingCfg(
                actuator_joint="stick_prismatic_joint",
                coefficients=(
                    0.000356324465075,
                    -0.285728417379,
                    -0.0112683792482,
                    0.0050515325637,
                    -0.0114328936865,
                    0.00308886334905,
                ),
            ),
        }
        robot.kinematic_chains = {
            "crane_tip": KinematicChainCfg(
                base_body="RearFrame",
                end_body="CraneExtension",
            ),
        }


@configclass
class LogGraspingCylindricalTaskSpaceEnvCfg(LogGraspingTaskSpaceEnvCfg):
    """Log grasping environment with cylindrical crane-tip velocity control."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.task_space_actions = BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            cylindrical_origin_joint_name="slew_hinge_joint",
            cylindrical_origin_attachment_index=1,
            theta_joint_name="slew_hinge_joint",
            action_bounds=(-1, 1),
            scale=(1, 1, 1),
        )
