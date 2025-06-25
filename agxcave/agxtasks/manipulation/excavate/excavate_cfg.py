# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later
import agxSDK

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials import ExcavatorTerrainContactMaterialCfg
from agxcave.agxenvs.scene.materials import ExcavatorTerrainContactMaterial
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.ui import KeyboardControlCfg
import agxcave.agxenvs.assets.models.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainGeneratorCfg
from agxcave.agxtasks.manipulation.excavate.mdp import JointActionCfg
from agxcave.agxtasks.manipulation.excavate.mdp import JointActionTerm
import agxcave.agxenvs.mdp as mdp

# from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

from agxcave.agxenvs.terrains import HeightFieldCfg
from agxcave.agxenvs.terrains.heighfield_cfg import GaussianFnCfg


@configclass
class ExcavateSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KOMATSU_EXCAVATOR_CFG
    terrain = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=HeightFieldCfg(
            terrain_material="SAND_1",
            height_fn_cfg=GaussianFnCfg(
                amplitude=1,
                center=(0.0, 5.0),
                sigma_x=2.0,
                sigma_y=1.0,
            ),
        ),
        render_heights=False,
        render_compaction=True,
    )
    contact_material = ExcavatorTerrainContactMaterialCfg(
        asset_name = "robot",
        class_type=ExcavatorTerrainContactMaterial
    )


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
    bucket_rot = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_rot_velocty_input,
        scale=0.6,
        clip=(-0.9, 0.9),
    )
    bucket_tilt = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_tilt_velocity_input,
        scale=0.1,
    )


@configclass
class RewardsCfg:
    dummy = RewardTermCfg(
        func=lambda _: torch.tensor(1),
        weight=1.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_dummy = ObservationTermCfg(
            func=lambda: torch.tensor(1),
        )


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 10000},
    )


@configclass
class EventsCfg:
    reset_manipulator = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                "KomatsuExcavator.RightBoomPrismatic": (0.15, 0.15),
                "KomatsuExcavator.ArmPrismatic": (0.4, 0.4),
                "KomatsuExcavator.BucketPrismatic": (0, 0),
                "KomatsuExcavator.RightTiltPrismatic": (0, 0),
                "KomatsuExcavator.TiltRotHinge": (0, 0),
            },
        },
    )


@configclass
class KeyboardCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "Boom": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="Boom - 'F1'/'F2' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "Arm": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="Arm - 'F3'/'F4' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F5,
                key_negative=agxSDK.GuiEventListener.KEY_F6,
                doc="Bucket curl - 'F5'/'F6' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket_rot": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="Bucket rot - 'Left arrow'/'Right arrow' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket_tilt": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F7,
                key_negative=agxSDK.GuiEventListener.KEY_F8,
                doc="Bucket tilt - 'F7'/'F8' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


@configclass
class ExcavationEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: ExcavateSceneCfg = ExcavateSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10

    # Optional
    teleoperation: KeyboardCfg = KeyboardCfg()
    events: EventsCfg = EventsCfg()
    # commands: CommandsCfg = CommandsCfg()
