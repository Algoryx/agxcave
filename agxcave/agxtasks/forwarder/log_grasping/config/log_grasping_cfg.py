import numpy as np

import math

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import (
    FORWARDER_GRAPPLE_LOG_CFG,
    FORWARDER_TIRE_TERRAIN_CFG,
    KomatsuForwarderCfg,
)
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LOG_LOG_CM_PARAMS, LogPileCfg, WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.mdp.actions.actions_cfg import JointVelocityActionCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BoomTipVelocityActionCfg,
    JointVelocityActionCfg,
)
from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg, PolynomialJointMappingCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.terrains import DeformableTerrainCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import IdealIMUCfg
from agxcave.agxenvs import mdp
from .contact_material_cfg import LOG_TERRAIN_CFG



JOINT_NAMES = (
    "slew_hinge_joint",
    "boom_prismatic_joint",
    "stick_prismatic_joint",
    "extension_prismatic_joint",
    "grapple_grip_hinge_joint",
    "grapple_rotate_hinge_joint",
)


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
        joint_names=JOINT_NAMES,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0),
            joint_pos={
                "boom_prismatic_joint": 0.405,
                "stick_prismatic_joint": -0.387,
                "extension_prismatic_joint": -0.351,
            },
        ),
        controllers={name: ImplicitJointControllerCfg(locked_at_zero_speed=True) for name in JOINT_NAMES},
    )
    reset_relaxation = ResetRelaxationCfg(
        max_steps=50,
        stable_steps=2,
        log_every_n_steps=30,
    )
    imu = IdealIMUCfg(
        attachment_frame_name="front_frame_observer",
        euler_angle_adjustment=(0.0, 0.0, -math.pi / 2),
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
class LogGraspingBoomTipSceneCfg(LogGraspingSceneCfg):
    robot = LogGraspingSceneCfg().robot.replace(
        joint_names=(
            "slew_hinge_joint",
            "boom_prismatic_joint",
            "stick_prismatic_joint",
            "extension_prismatic_joint",
            "grapple_grip_hinge_joint",
            "grapple_rotate_hinge_joint",
            "boom_hinge_joint",
            "stick_hinge_joint",
        ),
        joint_mappings={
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
        },
        kinematic_chains={
            "crane_tip": KinematicChainCfg(
                base_body="RearFrame",
                end_body="CraneExtension",
            ),
        },
    )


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
class BoomTipActionCfg(ConfigBase):
    task_space_actions = BoomTipVelocityActionCfg(
        asset_name="robot",
        chain_name="crane_tip",
        slew_joint_name="slew_hinge_joint",
        action_bounds=(-1, 1),
        scale=(0.5, 0.25, 0.5),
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
class LogGraspingBoomTipControlEnvCfg(LogGraspingEnvCfg):
    scene: LogGraspingBoomTipSceneCfg = LogGraspingBoomTipSceneCfg()
    actions: BoomTipActionCfg = BoomTipActionCfg()
