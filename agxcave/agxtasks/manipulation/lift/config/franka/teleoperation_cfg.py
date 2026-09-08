from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleoperation import KeyboardControlCfg
from agxcave.agxenvs.ui.teleoperation.keyboard.keys import Key
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "panda_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_joint2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_joint3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_joint4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_joint5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_joint6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_joint7": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F5,
                key_decrease=Key.KEY_F6,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                increment=1.0,
                max_value=None,
                min_value=None,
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
