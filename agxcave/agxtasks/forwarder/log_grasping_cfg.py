# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later

import agxSDK

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
import agxcave.agxenvs.assets.KomatsuForwarder.control_signals as ctrl_sgns
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg, WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import CylinderLog
from agxcave.agxenvs.terrains import TerrainModelCfg, GaussianFnCfg
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
    JointActionTerm,
    JointActionCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import TIRE_TERRAIN_CFG
from agxcave.agxenvs.ui import KeyboardControlCfg
from agxcave.agxenvs import mdp


@configclass
class LogGraspingSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(1, -30, 15),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(actions_to_screen=True, observations_to_screen=True)
    robot = KOMATSU_FORWARDER_CFG
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        height_fn_cfg=GaussianFnCfg(
            amplitude=1.5,
            center=(9.0, 0.0),
            sigma_x=2.0,
            sigma_y=4.0,
        ),
        render_heights=False,
        render_compaction=True,
    )
    log_pile = LogPileCfg(
        num_logs=3,
        wood_log_cfg=WoodLogCfg(
            class_type=CylinderLog,
            diameter=0.2,
            length=5.5
        )
    )
    tire_terrain_cm = TIRE_TERRAIN_CFG


@configclass
class ActionCfg:
    slew = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.slew_velocity_input,
        scale=0.5,
    )
    boom = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.boom_velocity_input,
        scale=0.2,
    )
    stick = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.stick_velocity_input,
        scale=0.2,
    )
    extension = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.extension_velocity_input,
        scale=0.8,
    )
    grapple_grip = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.grapple_grip_velocity_input,
        scale=0.8,
    )
    grapple_rotate = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.grapple_rotate_velocity_input,
        scale=0.5,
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
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 1000},
    )


@configclass
class KeyboardCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "Slew": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left'/'Right' for positive/negative",
                increment=0.3,
                max_value=0.6,
                min_value=-0.6,
            ),
            "Boom": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Up,
                key_negative=agxSDK.GuiEventListener.KEY_Down,
                doc="'Up'/'Down' for positive/negative",
                increment=0.2,
                max_value=0.4,
                min_value=-0.4,
            ),
            "Stick": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.25,
                max_value=0.5,
                min_value=-0.5,
            ),
            "Extension": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "Grapple grip": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F5,
                key_negative=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "Grapple rotate": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F7,
                key_negative=agxSDK.GuiEventListener.KEY_F8,
                doc="'F7'/'F8' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
        }
    )


@configclass
class LogGraspingEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: LogGraspingSceneCfg = LogGraspingSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10

    # Optional
    teleoperation: KeyboardCfg = KeyboardCfg()
    #  events: EventsCfg = EventsCfg()
    # commands: CommandsCfg = CommandsCfg()
