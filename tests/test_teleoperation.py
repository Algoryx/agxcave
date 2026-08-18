from dataclasses import fields

import pytest

import agxSDK

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.mdp.actions.actions_cfg import BinaryJointActionCfg, JointActionCfg
from agxcave.agxenvs.ui.teleoperation import KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.manipulation.lift.config.franka.joint_position_env_cfg import FrankaCubeLiftEnvCfg


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        # The mappings are intentionally defined scrambled to ensure they are
        # automatically reordered.
        scalar_mappings={
            "panda_joint2": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="3",
                key_decrease="4",
                doc="'3'/'4' for joint2",
            ),
            "panda_joint4": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="7",
                key_decrease="8",
                doc="'7'/'8' for joint4",
            ),
            "panda_joint1": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="1",
                key_decrease="2",
                doc="'1'/'2' for joint1",
            ),
            "panda_joint5": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F1,
                key_decrease=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for joint5",
            ),
            "panda_joint7": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F5,
                key_decrease=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for joint7",
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="o",
                key_decrease="p",
                doc="'o'/'p' to open/close gripper",
            ),
            "panda_joint3": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="5",
                key_decrease="6",
                doc="'5'/'6' for joint3",
            ),
            "panda_joint6": KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F3,
                key_decrease=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for joint6",
            ),
        }
    )


@pytest.fixture()
def env_cfg() -> FrankaCubeLiftEnvCfg:
    cfg = FrankaCubeLiftEnvCfg()
    cfg.sim.headless = True
    cfg.sim.render_interval = 0

    cfg.teleoperation = KeyboardTeleoperationCfg()

    return cfg


def test_teleoperation_mapping_ordered_by_action(env_cfg):
    """Ensures the teleoperation mappings are ordered by action.

    Teleoperation works by overriding the action vector. It is therefore
    important that each teleoperation mapping is mapped to the correct action.
    This mapping should be correct independent of the order that the mappings
    are defined in the teleoperation config.

    This test validates the mappings by defining them in a scrambled order.
    """

    # Actions define the correct joint order.
    joint_names_from_actions: list[str] = []
    for action in fields(env_cfg.actions):
        action_cfg = getattr(env_cfg.actions, action.name)
        assert isinstance(action_cfg, JointActionCfg) or isinstance(action_cfg, BinaryJointActionCfg)
        assert action_cfg.joint_names is not None
        joint_names_from_actions.extend(action_cfg.joint_names)

    # Original keyboard config have mappings not defined in the same order as the actions.
    teleoperation_cfg = env_cfg.teleoperation
    assert isinstance(teleoperation_cfg, KeyboardTeleoperationCfg)
    unsorted_keyboard_control_cfg = teleoperation_cfg.keyboard_control
    joint_names_from_unsorted_mappings = list(unsorted_keyboard_control_cfg.scalar_mappings.keys())
    assert len(joint_names_from_unsorted_mappings) == len(joint_names_from_actions)

    # Ensure original keyboard mapping is defined in an incorrect order.
    assert not all(
        correct_name == unsorted_name
        for correct_name, unsorted_name in zip(joint_names_from_actions, joint_names_from_unsorted_mappings)
    )

    # The environment should hold a modified keyboard config with mappings sorted by action.
    env = ManagerBasedEnv(cfg=env_cfg)
    try:
        sorted_keyboard_control_cfg = env.cfg.teleoperation
        assert isinstance(sorted_keyboard_control_cfg, KeyboardControlCfg)
        joint_names_from_sorted_mappings = list(sorted_keyboard_control_cfg.scalar_mappings.keys())
        assert len(joint_names_from_sorted_mappings) == len(joint_names_from_actions)

        # Ensure updated keyboard mapping is sorted correctly.
        assert all(
            correct_name == sorted_name
            for correct_name, sorted_name in zip(joint_names_from_actions, joint_names_from_sorted_mappings)
        )
    finally:
        env.close()
