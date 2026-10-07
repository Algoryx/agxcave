from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_12_WARA_SCHUNK_EGU_60_CFG
from agxcave.agxenvs.ui.teleoperation import Key, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg

GOFA_GRIPPER_JOINT_NAME = GOFA_12_WARA_SCHUNK_EGU_60_CFG.joint_names[-1]
NO_LIMIT = float("inf")


@configclass
class KeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "joint_1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint_2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint_3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint_4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint_5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            "joint_6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
                increment=0.5,
                max_value=None,
                min_value=None,
            ),
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                increment=2.0,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    return add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )
