from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
from agxcave.agxenvs.ui.teleoperation import KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass

GOFA_GRIPPER_JOINT_NAME = GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.joint_names[-1]


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        position_mappings={
            "position": KeyboardControlCfg.PositionKeyMappingCfg(
                doc="Position",
                x=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="2",
                    key_decrease="1",
                    doc="'1'/'2' for x-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                y=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="4",
                    key_decrease="3",
                    doc="'3'/'4' for y-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                z=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="6",
                    key_decrease="5",
                    doc="'5'/'6' for z-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
            ),
        },
        scalar_mappings={
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="o",
                key_decrease="p",
                doc="'o'/'p' to open/close gripper",
                increment=1.0,
                max_value=None,
                min_value=None,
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
        cfg.scene.scene_decorator.observations_to_screen = False
        cfg.scene.scene_decorator.rewards_to_screen = False

    cfg.terminations.max_steps.params["limit"] = 4000  # type: ignore

    if device_type.lower() != "keyboard":
        raise ValueError("GoFa teleoperation only supports keyboard in the current state.")

    cfg.teleoperation = KeyboardTeleoperationCfg()
    return cfg
