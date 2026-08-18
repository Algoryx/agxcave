import agxSDK

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleoperation import KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass


NO_LIMIT = float("inf")


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        scalar_mappings={
            "panda_joint1": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="1",
                key_decrease="2",
                doc="'1'/'2' for joint1",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_joint2": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="3",
                key_decrease="4",
                doc="'3'/'4' for joint2",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_joint3": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="5",
                key_decrease="6",
                doc="'5'/'6' for joint3",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_joint4": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="7",
                key_decrease="8",
                doc="'7'/'8' for joint4",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_joint5": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F1,
                key_decrease=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for joint5",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_joint6": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F3,
                key_decrease=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for joint6",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_joint7": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F5,
                key_decrease=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for joint7",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="o",
                key_decrease="p",
                doc="'o'/'p' to open/close gripper",
                increment=1.0,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
        }
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str = "keyboard",
    show_transitions: bool = False,
):
    if show_transitions:
        cfg.scene.scene_decorator.actions_to_screen = True
        cfg.scene.scene_decorator.observations_to_screen = True
        cfg.scene.scene_decorator.rewards_to_screen = True

    cfg.terminations.max_steps.params["limit"] = 4000

    if device_type.lower() != "keyboard":
        raise ValueError("Franka teleoperation only supports keyboard in the current state.")

    cfg.teleoperation = KeyboardTeleoperationCfg()
    return cfg
