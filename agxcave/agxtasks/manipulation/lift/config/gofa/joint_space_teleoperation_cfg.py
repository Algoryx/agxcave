from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
from agxcave.agxenvs.ui.teleoperation import Key, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass


GOFA_GRIPPER_JOINT_NAME = GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.joint_names[-1]


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                doc="'1'/'2' for joint1",
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
                doc="'3'/'4' for joint2",
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
                doc="'5'/'6' for joint3",
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
                doc="'7'/'8' for joint4",
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                doc="'F1'/'F2' for joint5",
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
                doc="'F3'/'F4' for joint6",
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                doc="'o'/'p' to open/close gripper",
                increment=2.0,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str = "joystick",
    show_transitions: bool = False,
):
    if show_transitions:
        cfg.scene.scene_decorator.actions_to_screen = True
        cfg.scene.scene_decorator.observations_to_screen = True
        cfg.scene.scene_decorator.rewards_to_screen = True

    cfg.terminations.max_steps.params["limit"] = 4000

    if device_type.lower() != "keyboard":
        raise ValueError("GoFa teleoperation only supports keyboard in the current state.")

    cfg.teleoperation = KeyboardTeleoperationCfg()
    return cfg
