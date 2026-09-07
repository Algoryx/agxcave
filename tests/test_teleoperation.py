from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast

import pygame
import pytest
import torch

try:
    import agx
    from agxPythonModules.utils.callbacks import KeyboardCallback
except Exception as exception:
    raise RuntimeError(
        f"AGX Dynamics bindings are required for tests in {Path(__file__).name}. "
        "Install AGX and ensure the environment is configured."
    ) from exception

from agxcave.agxenvs.assets.articulation_cfg import ArticulationCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.kinematic_chain_cfg import KinematicChainCfg
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg, TerminationsCfg
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg, TerminationTermCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointActionCfg,
    BinaryJointPositionActionCfg,
    JointActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
)
from agxcave.agxenvs.scene.interactive_scene_cfg import InteractiveSceneCfg
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.ui.teleoperation import (
    Button,
    JoystickControlCfg,
    Key,
    KeyboardControlCfg,
    TeleoperationControlCfg,
)
from agxcave.agxenvs.ui.teleoperation.joystick.buttons import RESERVED_BUTTONS
from agxcave.agxenvs.ui.teleoperation.joystick.control import JoystickMappingContext
from agxcave.agxenvs.ui.teleoperation.joystick.mapping import (
    JoystickPoseMapping,
    JoystickPositionActionMapping,
    JoystickScalarActionAnalogMapping,
    JoystickScaleModifierMapping,
)
from agxcave.agxenvs.ui.teleoperation.joystick.mapping_cfg import JoystickScalarActionAnalogMappingCfg
from agxcave.agxenvs.ui.teleoperation.keyboard.control import KeyboardMappingContext
from agxcave.agxenvs.ui.teleoperation.keyboard.keys import RESERVED_KEYS
from agxcave.agxenvs.ui.teleoperation.keyboard.mapping import (
    KeyboardScalarActionMapping,
    KeyboardScaleModifierKeyMapping,
)
from agxcave.agxenvs.ui.teleoperation.mapping import PositionActionMapping, ScalarActionMapping
from agxcave.agxenvs.utils import agx_math
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxtasks.manipulation.lift.config.franka.joint_position_env_cfg import (
    FRANKA_ARM_DEFAULTS,
    FRANKA_ARM_JOINTS,
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = MISSING


@configclass
class ObservationsCfg: ...


@configclass
class RewardsCfg: ...


@configclass
class ActionsCfg:
    arm_action: ActionTermCfg = MISSING
    gripper_action: BinaryJointPositionActionCfg = MISSING


@configclass
class MultiArmActionsCfg:
    arm_1_action: ActionTermCfg = MISSING
    arm_2_action: ActionTermCfg = MISSING


@configclass
class OrderedKeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        # The mappings are intentionally defined in the same order as the corresponding actions.
        action_mappings={
            "panda_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                doc="'1'/'2' for joint1",
            ),
            "panda_joint2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
                doc="'3'/'4' for joint2",
            ),
            "panda_joint3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
                doc="'5'/'6' for joint3",
            ),
            "panda_joint4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
                doc="'7'/'8' for joint4",
            ),
            "panda_joint5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                doc="'F1'/'F2' for joint5",
            ),
            "panda_joint6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
                doc="'F3'/'F4' for joint6",
            ),
            "panda_joint7": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F5,
                key_decrease=Key.KEY_F6,
                doc="'F5'/'F6' for joint7",
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                doc="'o'/'p' to open/close gripper",
            ),
        }
    )


@configclass
class OrderedJoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        # The mappings are intentionally defined in the same order as the corresponding actions.
        action_mappings={
            "panda_joint1": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=0,
                doc="Left stick left/right for joint1",
            ),
            "panda_joint2": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=1,
                doc="Left stick up/down for joint2",
            ),
            "panda_joint3": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=3,
                doc="Right stick up/down for joint3",
            ),
            "panda_joint4": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=4,
                doc="Right stick left/right for joint4",
            ),
            "panda_joint5": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=0,
                button_decrease=1,
                doc="'F1'/'F2' for joint5",
            ),
            "panda_joint6": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=2,
                button_decrease=3,
                doc="'F3'/'F4' for joint6",
            ),
            "panda_joint7": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=4,
                button_decrease=5,
                doc="'F5'/'F6' for joint7",
            ),
            "panda_finger_joint1": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=6,
                button_decrease=7,
                doc="'o'/'p' to open/close gripper",
            ),
        }
    )


@configclass
class UnorderedKeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        # The mappings are intentionally defined scrambled to ensure they are
        # automatically reordered.
        action_mappings={
            "panda_joint2": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
                doc="'3'/'4' for joint2",
            ),
            "panda_joint4": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
                doc="'7'/'8' for joint4",
            ),
            "non_existing_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_9,
                key_decrease=Key.KEY_0,
                doc="this mapping should be filtered out",
            ),
            "panda_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                doc="'1'/'2' for joint1",
            ),
            "panda_joint5": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                doc="'F1'/'F2' for joint5",
            ),
            "panda_joint7": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F5,
                key_decrease=Key.KEY_F6,
                doc="'F5'/'F6' for joint7",
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                doc="'o'/'p' to open/close gripper",
            ),
            "panda_joint3": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
                doc="'5'/'6' for joint3",
            ),
            "panda_joint6": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
                doc="'F3'/'F4' for joint6",
            ),
        }
    )


@configclass
class UnorderedJoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        # The mappings are intentionally defined scrambled to ensure they are
        # automatically reordered.
        action_mappings={
            "panda_joint2": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=1,
                doc="Left stick up/down for joint2",
            ),
            "panda_joint4": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=4,
                doc="Right stick left/right for joint4",
            ),
            "non_existing_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=11,
                button_decrease=12,
                doc="this mapping should be filtered out",
            ),
            "panda_joint1": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=0,
                doc="Left stick left/right for joint1",
            ),
            "panda_joint5": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=0,
                button_decrease=1,
                doc="'F1'/'F2' for joint5",
            ),
            "panda_joint7": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=4,
                button_decrease=5,
                doc="'F5'/'F6' for joint7",
            ),
            "panda_finger_joint1": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=6,
                button_decrease=7,
                doc="'o'/'p' to open/close gripper",
            ),
            "panda_joint3": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=3,
                doc="Right stick up/down for joint3",
            ),
            "panda_joint6": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=2,
                button_decrease=3,
                doc="'F3'/'F4' for joint6",
            ),
        }
    )


@configclass
class ArmFirstKeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_action": KeyboardControlCfg.PositionActionMappingCfg(
                doc="",
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_1,
                    key_decrease=Key.KEY_2,
                    doc="",
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_3,
                    key_decrease=Key.KEY_4,
                    doc="",
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_5,
                    key_decrease=Key.KEY_6,
                    doc="",
                ),
            ),
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                doc="'o'/'p' to open/close gripper",
            ),
        }
    )


@configclass
class ArmLastKeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "panda_finger_joint1": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                doc="'o'/'p' to open/close gripper",
            ),
            "arm_action": KeyboardControlCfg.PositionActionMappingCfg(
                doc="",
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_1,
                    key_decrease=Key.KEY_2,
                    doc="",
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_3,
                    key_decrease=Key.KEY_4,
                    doc="",
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_5,
                    key_decrease=Key.KEY_6,
                    doc="",
                ),
            ),
        }
    )


@configclass
class MultiArmKeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_1_action": KeyboardControlCfg.PositionActionMappingCfg(
                doc="",
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_1,
                    key_decrease=Key.KEY_2,
                    doc="",
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_3,
                    key_decrease=Key.KEY_4,
                    doc="",
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_5,
                    key_decrease=Key.KEY_6,
                    doc="",
                ),
            ),
            "arm_2_action": KeyboardControlCfg.PositionActionMappingCfg(
                doc="",
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F1,
                    key_decrease=Key.KEY_F2,
                    doc="",
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F3,
                    key_decrease=Key.KEY_F4,
                    doc="",
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F5,
                    key_decrease=Key.KEY_F6,
                    doc="",
                ),
            ),
        }
    )


@dataclass
class MockKeyboardEvent:
    def __init__(self, down: bool) -> None:
        self._down = down

    @property
    def down(self):
        return self._down


@pytest.fixture()
def mock_manager_based_env_without_actions():
    class MockActionManager:
        @property
        def active_terms(self):
            return []

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_single_action():

    @dataclass
    class MockAction:
        action_names = ("action",)

    @dataclass
    class MockActionManager:
        _action = MockAction()

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, _):
            return self._action

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_three_actions():

    @dataclass
    class MockAction:
        action_names = ("action_1", "action_2", "action_3")

    @dataclass
    class MockActionManager:
        _actions = (MockAction(), MockAction(), MockAction())

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, name: str):
            index = self._actions.index(name)
            return self._actions[index]

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_relative_task_space_action():
    @dataclass
    class MockActionCfg:
        use_relative_targets = True

    @dataclass
    class MockAction:
        action_names = None
        cfg = MockActionCfg()

    @dataclass
    class MockActionManager:
        _action = MockAction()

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, _):
            return self._action

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture()
def mock_manager_based_env_with_absolute_task_space_action():
    @dataclass
    class MockActionCfg:
        use_relative_targets = False
        scale = 0.5

    @dataclass
    class MockAction:
        action_names = None
        cfg = MockActionCfg()

        def get_current_pose_b(self) -> agx_math.AgxPose:
            return agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.11, 0.0)), agx.Vec3(1.2, 3.4, 5.6)

    @dataclass
    class MockActionManager:
        _action = MockAction()

        @property
        def active_terms(self):
            return ("action_term",)

        def get_term(self, _):
            return self._action

    @dataclass
    class MockEnv:
        action_manager = MockActionManager()

    return MockEnv()


@pytest.fixture(autouse=True)
def mock_joystick(monkeypatch):
    class MockJoystick:
        def get_axis(self, _) -> float:
            return 0.0

        def get_hat(self, _) -> tuple[float, float]:
            return 0.0, 0.0

        def get_button(self, _) -> bool:
            return False

    # Mock that one joystick is connected.
    monkeypatch.setattr(pygame.joystick, "get_count", lambda: 1)
    monkeypatch.setattr(pygame.joystick, "Joystick", lambda _: MockJoystick())


@pytest.fixture(autouse=True)
def mock_keyboard(monkeypatch):
    monkeypatch.setattr(KeyboardCallback, "bind", lambda name, key, callback, mode=None: None)


@pytest.fixture()
def env_cfg() -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=SceneCfg(robot=FRANKA_PANDA_CFG),
        observations=ObservationsCfg(),
        rewards=RewardsCfg(),
        actions=ActionsCfg(
            arm_action=JointPositionActionCfg(
                asset_name="robot",
                joint_names=FRANKA_ARM_JOINTS,
                scale=0.5,
                offset=FRANKA_ARM_DEFAULTS,
                action_bounds=(-100, 100),
            ),
            gripper_action=BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=("panda_finger_joint1",),
                open_command={"panda_finger_joint1": 0.04},
                close_command={"panda_finger_joint1": 0.0},
            ),
        ),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda: torch.empty(0))),
    )


@pytest.fixture()
def task_space_env_cfg() -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=SceneCfg(robot=FRANKA_PANDA_CFG),
        observations=ObservationsCfg(),
        rewards=RewardsCfg(),
        actions=ActionsCfg(
            arm_action=TaskSpacePositionActionCfg(
                asset_name="robot",
                chain_name="arm",
            ),
            gripper_action=BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=("panda_finger_joint1",),
                open_command={"panda_finger_joint1": 0.04},
                close_command={"panda_finger_joint1": 0.0},
            ),
        ),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda: torch.empty(0))),
    )


@pytest.fixture()
def multi_arm_env_cfg() -> ManagerBasedEnvCfg:
    robot = FRANKA_PANDA_CFG
    # Add a kinematic chain for the second task-space mapping.
    robot.kinematic_chains["arm_2"] = KinematicChainCfg(
        base_body="panda_link0",
        end_body="panda_hand",
        ee_frame_name="panda_hand.ee_frame",
    )

    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=SceneCfg(robot=robot),
        observations=ObservationsCfg(),
        rewards=RewardsCfg(),
        actions=MultiArmActionsCfg(
            arm_1_action=TaskSpacePoseActionCfg(
                asset_name="robot",
                chain_name="arm",
            ),
            arm_2_action=TaskSpacePoseActionCfg(
                asset_name="robot",
                chain_name="arm_2",
            ),
        ),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda: torch.empty(0))),
    )


def test_cannot_create_joystick_mapping_without_joystick_connected(monkeypatch):
    """Ensures joystick mappings require a joystick to be connected."""

    # Moch that no joystick is connected.
    monkeypatch.setattr(pygame.joystick, "get_count", lambda: 0)

    mappping_cfg = JoystickScalarActionAnalogMappingCfg(axis=0, doc="placeholder_mapping")
    with pytest.raises(RuntimeError, match="No joystick detected"):
        mappping_cfg.class_type(mappping_cfg, "placeholder_name", None)


def test_can_create_joystick_mapping_with_joystick_connected():
    """Ensures a joystick mapping can be created if a joystick is connected."""

    mappping_cfg = JoystickScalarActionAnalogMappingCfg(axis=0, doc="placeholder_mapping")
    mappping_cfg.class_type(mappping_cfg, "placeholder_name", JoystickMappingContext())


def test_cannot_create_control_base_class(env_cfg):
    """Ensures base control class cannot be created."""

    control_cfg = TeleoperationControlCfg()
    env = ManagerBasedEnv(cfg=env_cfg)
    try:
        with pytest.raises(TypeError, match="abstract"):
            control_cfg.class_type(env, control_cfg)
    finally:
        env.close()


def test_cannot_create_keyboard_control_with_missing_mappings(env_cfg):
    """Ensures keyboard control with missing mappings cannot be created."""

    control_cfg = KeyboardControlCfg()
    env = ManagerBasedEnv(cfg=env_cfg)

    try:
        with pytest.raises(RuntimeError, match="No teleoperation mapping specified"):
            control_cfg.class_type(env, control_cfg)
    finally:
        env.close()


def test_cannot_create_joystick_control_with_missing_mappings(env_cfg):
    """Ensures joystick control with missing mappings cannot be created."""

    control_cfg = JoystickControlCfg()
    env = ManagerBasedEnv(cfg=env_cfg)

    try:
        with pytest.raises(RuntimeError, match="No teleoperation mapping specified"):
            control_cfg.class_type(env, control_cfg)
    finally:
        env.close()


def test_can_create_keyboard_control_with_correct_mappings(env_cfg):
    """Ensures keyboard control with correct mappings can be created."""

    # Create env without teleoperation so that we can create the teleoperation ourselves within the try-catch block.
    env = ManagerBasedEnv(cfg=env_cfg)

    try:
        teleoperation_cfg = OrderedKeyboardTeleoperationCfg()
        control_cfg = teleoperation_cfg.keyboard_control
        assert isinstance(control_cfg, KeyboardControlCfg)

        control_cfg.class_type(env, control_cfg)
    finally:
        env.close()


def test_can_create_joystick_control_with_correct_mappings(env_cfg):
    """Ensures joystick control with correct mappings can be created."""

    # Create env without teleoperation so that we can create the teleoperation ourselves within the try-catch block.
    env = ManagerBasedEnv(cfg=env_cfg)

    try:
        teleoperation_cfg = OrderedJoystickTeleoperationCfg()
        control_cfg = teleoperation_cfg.joystick_control
        assert isinstance(control_cfg, JoystickControlCfg)

        control_cfg.class_type(env, control_cfg)
    finally:
        env.close()


def test_keyboard_mappings_ordered_by_action(env_cfg):
    """Ensures the teleoperation mappings are ordered by action.

    Teleoperation works by overriding the action vector. It is therefore
    important that each teleoperation mapping is mapped to the correct action.
    This mapping should be correct independent of the order that the mappings
    are defined in the teleoperation config.

    This test validates the mappings by defining them in a scrambled order.
    Also, the config includes an extra mapping without a corresponding action
    which should be filtered out.
    """

    env_cfg.teleoperation = UnorderedKeyboardTeleoperationCfg()
    env = ManagerBasedEnv(cfg=env_cfg)

    try:
        # Actions define the correct joint order.
        joint_names_from_actions: list[str] = []
        for action in fields(env_cfg.actions):
            action_cfg = getattr(env_cfg.actions, action.name)
            assert isinstance(action_cfg, JointActionCfg) or isinstance(action_cfg, BinaryJointActionCfg)
            assert action_cfg.joint_names is not None
            joint_names_from_actions.extend(action_cfg.joint_names)

        # Original keyboard config have mappings not defined in the same order as the actions.
        teleoperation_cfg = env_cfg.teleoperation
        assert isinstance(teleoperation_cfg, UnorderedKeyboardTeleoperationCfg)
        unsorted_control_cfg = teleoperation_cfg.keyboard_control
        joint_names_from_unsorted_mappings = list(unsorted_control_cfg.action_mappings.keys())

        # Ensure the config includes one mapping too many.
        assert len(joint_names_from_unsorted_mappings) == len(joint_names_from_actions) + 1

        # Ensure original keyboard mapping is defined in an incorrect order.
        assert not all(
            correct_name == unsorted_name
            for correct_name, unsorted_name in zip(joint_names_from_actions, joint_names_from_unsorted_mappings)
        )

        # The teleoperation and control configs should also be available via the env.
        env_teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(env_teleoperation_cfg, UnorderedKeyboardTeleoperationCfg)
        env_control_cfg = env_teleoperation_cfg.keyboard_control
        assert isinstance(env_control_cfg, KeyboardControlCfg)

        # An instantiated keyboard control should have mappings sorted by action.
        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["keyboard_control"]
        joint_names_from_sorted_mappings = [name for name, _ in control._action_mappings]

        # Ensure the extra mapping was filtered out.
        assert len(joint_names_from_sorted_mappings) == len(joint_names_from_actions)

        # Ensure updated keyboard mapping is sorted correctly.
        assert all(
            correct_name == sorted_name
            for correct_name, sorted_name in zip(joint_names_from_actions, joint_names_from_sorted_mappings)
        )
    finally:
        env.close()


def test_joystick_mappings_ordered_by_action(env_cfg):
    """Same as `test_keyboard_mappings_ordered_by_action` but for joystick."""

    env_cfg.teleoperation = UnorderedJoystickTeleoperationCfg()
    env = ManagerBasedEnv(cfg=env_cfg)

    try:
        # Actions define the correct joint order.
        joint_names_from_actions: list[str] = []
        for action in fields(env_cfg.actions):
            action_cfg = getattr(env_cfg.actions, action.name)
            assert isinstance(action_cfg, JointActionCfg) or isinstance(action_cfg, BinaryJointActionCfg)
            assert action_cfg.joint_names is not None
            joint_names_from_actions.extend(action_cfg.joint_names)

        # Original joystick config have mappings not defined in the same order as the actions.
        teleoperation_cfg = env_cfg.teleoperation
        assert isinstance(teleoperation_cfg, UnorderedJoystickTeleoperationCfg)
        unsorted_control_cfg = teleoperation_cfg.joystick_control
        joint_names_from_unsorted_mappings = list(unsorted_control_cfg.action_mappings.keys())

        # Ensure the config includes one mapping too many.
        assert len(joint_names_from_unsorted_mappings) == len(joint_names_from_actions) + 1

        # Ensure original joystick mapping is defined in an incorrect order.
        assert not all(
            correct_name == unsorted_name
            for correct_name, unsorted_name in zip(joint_names_from_actions, joint_names_from_unsorted_mappings)
        )

        # The teleoperation and control configs should also be available via the env.
        env_teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(env_teleoperation_cfg, UnorderedJoystickTeleoperationCfg)
        env_control_cfg = env_teleoperation_cfg.joystick_control
        assert isinstance(env_control_cfg, JoystickControlCfg)

        # An instantiated keyboard control should have mappings sorted by action.
        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["joystick_control"]
        joint_names_from_sorted_mappings = [name for name, _ in control._action_mappings]

        # Ensure the extra mapping was filtered out.
        assert len(joint_names_from_sorted_mappings) == len(joint_names_from_actions)

        # Ensure updated joystick mapping is sorted correctly.
        assert all(
            correct_name == sorted_name
            for correct_name, sorted_name in zip(joint_names_from_actions, joint_names_from_sorted_mappings)
        )
    finally:
        env.close()


def test_multiple_task_space_mappings_map_to_different_actions(multi_arm_env_cfg):
    """Ensures multiple task-space mappings map to different actions.

    This ensures a task-space mapping is bound to an action by name, not type.
    """

    multi_arm_env_cfg.teleoperation = MultiArmKeyboardTeleoperationCfg()
    env = ManagerBasedEnv(cfg=multi_arm_env_cfg)

    try:
        teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(teleoperation_cfg, MultiArmKeyboardTeleoperationCfg)
        control_cfg = teleoperation_cfg.keyboard_control
        assert isinstance(control_cfg, KeyboardControlCfg)

        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["keyboard_control"]

        _, mapping_1 = control._action_mappings[0]
        _, mapping_2 = control._action_mappings[1]
        assert mapping_1 != mapping_2
    finally:
        env.close()


@pytest.mark.parametrize("TeleoperationCfg", [ArmFirstKeyboardTeleoperationCfg, ArmLastKeyboardTeleoperationCfg])
def test_mix_of_mapping_types_ordered_by_action(task_space_env_cfg, TeleoperationCfg):
    """Ensures different mapping types are ordered by action."""

    task_space_env_cfg.teleoperation = TeleoperationCfg()
    env = ManagerBasedEnv(cfg=task_space_env_cfg)

    try:
        teleoperation_cfg = env.cfg.teleoperation
        assert isinstance(teleoperation_cfg, ArmFirstKeyboardTeleoperationCfg | ArmLastKeyboardTeleoperationCfg)
        control_cfg = teleoperation_cfg.keyboard_control
        assert isinstance(control_cfg, KeyboardControlCfg)
        assert env.teleoperation_manager is not None
        control = env.teleoperation_manager._devices["keyboard_control"]

        _, mapping_1 = control._action_mappings[0]
        _, mapping_2 = control._action_mappings[1]
        assert isinstance(mapping_1, PositionActionMapping)
        assert isinstance(mapping_2, ScalarActionMapping)
    finally:
        env.close()


@pytest.mark.parametrize("reserved_key", RESERVED_KEYS)
def test_cannot_map_reserved_keys(reserved_key):
    """Ensures reserved keys cannot be mapped."""

    # Scalar mapping.
    scalar_mapping_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=reserved_key,
        key_decrease=Key.KEY_O,
        doc="",
    )
    with pytest.raises(ValueError, match="key is reserved"):
        scalar_mapping_cfg.class_type(scalar_mapping_cfg, "", KeyboardMappingContext())

    # Modifier mapping.
    modifier_mapping_cfg = KeyboardControlCfg.ScaleModifierMappingCfg(
        key=reserved_key,
        doc="",
    )
    with pytest.raises(ValueError, match="key is reserved"):
        modifier_mapping_cfg.class_type(modifier_mapping_cfg, "", KeyboardMappingContext())


@pytest.mark.parametrize("reserved_button", RESERVED_BUTTONS)
def test_cannot_map_reserved_buttons(reserved_button):
    """Ensures reserved buttons cannot be mapped."""

    # Scalar mapping.
    scalar_mapping = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_increase=reserved_button,
        button_decrease=Button.A,
        doc="",
    )
    with pytest.raises(ValueError, match="button is reserved"):
        scalar_mapping.class_type(scalar_mapping, "", JoystickMappingContext())

    # Modifier mapping.
    modifier_mapping = JoystickControlCfg.ScaleModifierMappingCfg(
        button=reserved_button,
        doc="",
    )
    with pytest.raises(ValueError, match="button is reserved"):
        modifier_mapping.class_type(modifier_mapping, "", JoystickMappingContext())


def test_cannot_map_key_twice():
    """Ensures keys are only mapped once."""

    # Duplicate keys in same mapping.
    context_1 = KeyboardMappingContext()
    mapping_1_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_0,
        doc="",
    )
    with pytest.raises(ValueError, match="key is already mapped"):
        mapping_1_cfg.class_type(mapping_1_cfg, "", context_1)

    # Duplicate keys across mappings.
    context_2 = KeyboardMappingContext()
    mapping_2a_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_1,
        doc="",
    )
    mapping_2b_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_2,
        doc="",
    )
    mapping_2a_cfg.class_type(mapping_2a_cfg, "", context_2)
    with pytest.raises(ValueError, match="key is already mapped"):
        mapping_2b_cfg.class_type(mapping_2b_cfg, "", context_2)

    # Duplicate keys across scalar and modifier mappings.
    context_3 = KeyboardMappingContext()
    mapping_3a_cfg = KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=Key.KEY_0,
        key_decrease=Key.KEY_1,
        doc="",
    )
    mapping_3b_cfg = KeyboardControlCfg.ScaleModifierMappingCfg(
        key=Key.KEY_0,
        doc="",
    )
    mapping_3a_cfg.class_type(mapping_3a_cfg, "", context_3)
    with pytest.raises(ValueError, match="key is already mapped"):
        mapping_3b_cfg.class_type(mapping_3b_cfg, "", context_3)


def test_cannot_map_axis_twice():
    """Ensures axes are only mapped once."""

    mapping_1_cfg = JoystickControlCfg.ScalarActionAnalogMappingCfg(
        axis=0,
        doc="",
    )
    mapping_2_cfg = JoystickControlCfg.ScalarActionAnalogMappingCfg(
        axis=0,
        doc="",
    )
    context = JoystickMappingContext()
    mapping_1_cfg.class_type(mapping_1_cfg, "", context)
    with pytest.raises(ValueError, match="axis is already mapped"):
        mapping_2_cfg.class_type(mapping_2_cfg, "", context)


def test_cannot_map_hat_twice():
    """Ensures hats are only mapped once."""

    mapping_1_cfg = JoystickControlCfg.ScalarActionHatMappingCfg(
        axis="x",
        doc="",
    )
    mapping_2_cfg = JoystickControlCfg.ScalarActionHatMappingCfg(
        axis="x",
        doc="",
    )
    context = JoystickMappingContext()
    mapping_1_cfg.class_type(mapping_1_cfg, "", context)
    with pytest.raises(ValueError, match="hat is already mapped"):
        mapping_2_cfg.class_type(mapping_2_cfg, "", context)


def test_cannot_map_button_twice():
    """Ensures buttons are only mapped once."""

    # Duplicate buttons in same mapping.
    context_1 = JoystickMappingContext()
    mapping_1_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_increase=Button.A,
        button_decrease=Button.A,
        doc="",
    )
    with pytest.raises(ValueError, match="button is already mapped"):
        mapping_1_cfg.class_type(mapping_1_cfg, "", context_1)

    # Duplicate buttons across mappings.
    context_2 = JoystickMappingContext()
    mapping_2a_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_increase=Button.A,
        button_decrease=Button.B,
        doc="",
    )
    mapping_2b_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_increase=Button.A,
        button_decrease=Button.X,
        doc="",
    )
    mapping_2a_cfg.class_type(mapping_2a_cfg, "", context_2)
    with pytest.raises(ValueError, match="button is already mapped"):
        mapping_2b_cfg.class_type(mapping_2b_cfg, "", context_2)

    # Duplicate buttons across scalar and modifier mappings.
    context_3 = JoystickMappingContext()
    mapping_3a_cfg = JoystickControlCfg.ScalarActionButtonMappingCfg(
        button_increase=Button.A,
        button_decrease=Button.B,
        doc="",
    )
    mapping_3b_cfg = JoystickControlCfg.ScaleModifierMappingCfg(
        button=Button.A,
        doc="",
    )
    mapping_3a_cfg.class_type(mapping_3a_cfg, "", context_3)
    with pytest.raises(ValueError, match="button is already mapped"):
        mapping_3b_cfg.class_type(mapping_3b_cfg, "", context_3)


def test_toggle_modifier_is_latching(mock_manager_based_env_without_actions):
    """Ensures modifier in toggle mode is latched after key press."""

    env = mock_manager_based_env_without_actions

    control_cfg = KeyboardControlCfg(
        modifier_mappings={
            "modifier": KeyboardControlCfg.ScaleModifierMappingCfg(
                doc="",
                mode="toggle",
                scaling=0.33,
                key=Key.KEY_0,
            ),
        }
    )
    control = control_cfg.class_type(env, control_cfg)

    mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, KeyboardScaleModifierKeyMapping)
    )

    # Validate initial scaling.
    assert control._context.scale_factors == [1.0]
    assert control._context.scaling == 1.0

    # Mock key press followed by key release.
    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Validate modified scaling during key press.
    assert control._context.scale_factors == pytest.approx((0.33,))
    assert control._context.scaling == pytest.approx(0.33)

    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)))

    # Validate modified scaling after key release.
    assert control._context.scale_factors == pytest.approx((0.33,))
    assert control._context.scaling == pytest.approx(0.33)


def test_hold_modifier_is_not_latching(mock_manager_based_env_without_actions):
    """Ensures modifier in hold mode is not latched after key release."""

    env = mock_manager_based_env_without_actions

    control_cfg = KeyboardControlCfg(
        modifier_mappings={
            "modifier": KeyboardControlCfg.ScaleModifierMappingCfg(
                doc="",
                mode="hold",
                scaling=0.67,
                key=Key.KEY_0,
            ),
        }
    )
    control = control_cfg.class_type(env, control_cfg)

    mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, KeyboardScaleModifierKeyMapping)
    )

    # Validate initial scaling.
    assert control._context.scale_factors == [
        1.0,
    ]
    assert control._context.scaling == 1.0

    # Mock key press followed by key release.
    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Validate modified scaling during key press.
    assert control._context.scale_factors == pytest.approx((0.67,))
    assert control._context.scaling == pytest.approx(0.67)

    mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)))

    # Validate original scaling after key release.
    assert control._context.scale_factors == [
        1.0,
    ]
    assert control._context.scaling == 1.0


def test_scale_is_product_of_multiple_modifiers(mock_manager_based_env_without_actions):
    """Ensures multiple modifiers contribute to the total scaling."""

    env = mock_manager_based_env_without_actions

    control_cfg = KeyboardControlCfg(
        modifier_mappings={
            "modifier_1": KeyboardControlCfg.ScaleModifierMappingCfg(
                doc="",
                mode="hold",
                scaling=0.5,
                key=Key.KEY_0,
            ),
            "modifier_2": KeyboardControlCfg.ScaleModifierMappingCfg(
                doc="",
                mode="hold",
                scaling=1.5,
                key=Key.KEY_1,
            ),
        }
    )
    control = control_cfg.class_type(env, control_cfg)

    # Validate initial scaling.
    assert control._context.scale_factors == [1.0, 1.0]
    assert control._context.scaling == 1.0

    # Toggle modifiers.
    for _, mapping in control._modifier_mappings:
        assert isinstance(mapping, KeyboardScaleModifierKeyMapping)
        mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Validate modified scaling.
    assert control._context.scale_factors == pytest.approx((0.5, 1.5))
    assert control._context.scaling == pytest.approx(0.75)


def test_keyboard_scaling_is_applied_before_mappings_are_read(mock_manager_based_env_with_single_action):
    """Ensures the keyboard scaling is up-to-date before being used."""

    env = mock_manager_based_env_with_single_action

    control_cfg = KeyboardControlCfg(
        action_mappings={
            "action": KeyboardControlCfg.ScalarActionMappingCfg(
                doc="",
                key_increase=Key.KEY_2,
                key_decrease=Key.KEY_1,
                min_value=None,
                max_value=None,
                increment=1.0,
            ),
        },
        modifier_mappings={
            "modifier": KeyboardControlCfg.ScaleModifierMappingCfg(
                doc="",
                mode="hold",
                scaling=1.5,
                key=Key.KEY_3,
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, KeyboardScalarActionMapping)
    )
    modifier_mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, KeyboardScaleModifierKeyMapping)
    )

    # Ensure scaling is not modified.
    assert control.get_action() == (0.0,)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)), should_increase=True)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)), should_increase=True)
    assert control.get_action() == (1.0,)

    # Enable modifier.
    modifier_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)))

    # Ensure scaling is modified.
    assert control.get_action() == (1.0,)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=True)), should_increase=True)
    scalar_mapping._key_callback(cast(KeyboardCallback.Data, MockKeyboardEvent(down=False)), should_increase=True)
    assert control.get_action() == pytest.approx((2.5,))


def test_joystick_scaling_is_applied_before_mappings_are_read(mock_manager_based_env_with_single_action, monkeypatch):
    """Ensures the joystick scaling is up-to-date before being used."""

    env = mock_manager_based_env_with_single_action

    control_cfg = JoystickControlCfg(
        action_mappings={
            "action": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                doc="",
                axis=0,
                magnitude=1.0,
            ),
        },
        modifier_mappings={
            "modifier": JoystickControlCfg.ScaleModifierMappingCfg(
                doc="",
                mode="hold",
                scaling=1.5,
                button=Button.X,
            ),
        },
    )
    control = control_cfg.class_type(env, control_cfg)

    scalar_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickScalarActionAnalogMapping)
    )
    modifier_mapping = next(
        mapping for _, mapping in control._modifier_mappings if isinstance(mapping, JoystickScaleModifierMapping)
    )

    # Ensure scaling is not modified.
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._joystick, "get_axis", lambda _: 1.0)
    assert control.get_action() == (1.0,)
    monkeypatch.setattr(scalar_mapping._joystick, "get_axis", lambda _: 0.0)
    assert control.get_action() == (0.0,)

    # Enable modifier.
    monkeypatch.setattr(modifier_mapping._joystick, "get_button", lambda _: True)

    # Ensure scaling is modified.
    assert control.get_action() == (0.0,)
    monkeypatch.setattr(scalar_mapping._joystick, "get_axis", lambda _: 1.0)
    assert control.get_action() == (1.5,)
    monkeypatch.setattr(scalar_mapping._joystick, "get_axis", lambda _: 0.0)
    assert control.get_action() == (0.0,)


def test_joystick_naming_convention_can_be_changed(mock_manager_based_env_with_single_action):
    """Ensures the specified naming convention is used."""

    env = mock_manager_based_env_with_single_action

    xbox_control_cfg = JoystickControlCfg(
        joystick_naming_convention="Xbox Series X",
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                doc="",
                button_increase=Button.A,
                button_decrease=Button.A,
            ),
        },
    )
    playstation_control_cfg = JoystickControlCfg(
        joystick_naming_convention="Playstation 5",
        action_mappings={
            "action": JoystickControlCfg.ScalarActionButtonMappingCfg(
                doc="",
                button_increase=Button.CROSS,
                button_decrease=Button.CROSS,
            ),
        },
    )

    with pytest.raises(ValueError, match="Cannot map button 'A'"):
        xbox_control_cfg.class_type(env, xbox_control_cfg)
    with pytest.raises(ValueError, match="Cannot map button 'Cross'"):
        playstation_control_cfg.class_type(env, playstation_control_cfg)


def test_relative_task_space_position_has_correct_output(
    mock_manager_based_env_with_relative_task_space_action, monkeypatch
):
    """Ensures task-space position mapping using relative actions works."""

    env = mock_manager_based_env_with_relative_task_space_action

    control_cfg = JoystickControlCfg(
        action_mappings={
            "action_term": JoystickControlCfg.PositionActionMappingCfg(
                doc="",
                x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=0,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=1,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=2,
                    magnitude=7.0,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    position_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPositionActionMapping)
    )
    x_mapping = position_mapping._x
    y_mapping = position_mapping._y
    z_mapping = position_mapping._z
    assert isinstance(x_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(y_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(z_mapping, JoystickScalarActionAnalogMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(x_mapping._joystick, "get_axis", lambda _: 1.0)
    monkeypatch.setattr(z_mapping._joystick, "get_axis", lambda _: 1.0)

    assert control.get_action() == pytest.approx((3.0, 0.0, 7.0))


def test_absolute_task_space_position_has_correct_output(
    mock_manager_based_env_with_absolute_task_space_action, monkeypatch
):
    """Ensures task-space position mapping using relative actions works."""

    env = mock_manager_based_env_with_absolute_task_space_action

    control_cfg = JoystickControlCfg(
        action_mappings={
            "action_term": JoystickControlCfg.PositionActionMappingCfg(
                doc="",
                x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=0,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=1,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=2,
                    magnitude=7.0,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    position_mapping = next(
        mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPositionActionMapping)
    )
    x_mapping = position_mapping._x
    y_mapping = position_mapping._y
    z_mapping = position_mapping._z
    assert isinstance(x_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(y_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(z_mapping, JoystickScalarActionAnalogMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(x_mapping._joystick, "get_axis", lambda _: 1.0)
    monkeypatch.setattr(z_mapping._joystick, "get_axis", lambda _: 1.0)

    action_initial_position = (1.2, 3.4, 5.6)
    action_scale = 0.5
    assert control.get_action() == pytest.approx(
        (
            action_initial_position[0] / action_scale + 3.0,
            action_initial_position[1] / action_scale,
            action_initial_position[2] / action_scale + 7.0,
        )
    )


def test_relative_task_space_pose_has_correct_output(
    mock_manager_based_env_with_relative_task_space_action, monkeypatch
):
    """Ensures task-space pose mapping using relative actions works."""

    env = mock_manager_based_env_with_relative_task_space_action

    control_cfg = JoystickControlCfg(
        action_mappings={
            "action_term": JoystickControlCfg.PoseActionMappingCfg(
                doc="",
                x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=0,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=1,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=2,
                    magnitude=7.0,
                ),
                rot_x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=3,
                    magnitude=0.3,
                ),
                rot_y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=4,
                    magnitude=0.5,
                ),
                rot_z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=5,
                    magnitude=0.7,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    pose_mapping = next(mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPoseMapping))
    x_mapping = pose_mapping._x
    y_mapping = pose_mapping._y
    z_mapping = pose_mapping._z
    rot_x_mapping = pose_mapping._rot_x
    rot_y_mapping = pose_mapping._rot_y
    rot_z_mapping = pose_mapping._rot_z
    assert isinstance(x_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(y_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(z_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(rot_x_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(rot_y_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(rot_z_mapping, JoystickScalarActionAnalogMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(x_mapping._joystick, "get_axis", lambda _: 1.0)
    monkeypatch.setattr(z_mapping._joystick, "get_axis", lambda _: 1.0)
    monkeypatch.setattr(rot_y_mapping._joystick, "get_axis", lambda _: 1.0)

    assert control.get_action() == pytest.approx((3.0, 0.0, 7.0, 0.0, 0.5, 0.0))


def test_absolute_task_space_pose_has_correct_output(
    mock_manager_based_env_with_absolute_task_space_action, monkeypatch
):
    """Ensures task-space pose mapping using relative actions works.

    The quaternion math could be tested more rigorously than this.
    """

    env = mock_manager_based_env_with_absolute_task_space_action

    control_cfg = JoystickControlCfg(
        action_mappings={
            "action_term": JoystickControlCfg.PoseActionMappingCfg(
                doc="",
                x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=0,
                    magnitude=3.0,
                ),
                y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=1,
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=2,
                    magnitude=7.0,
                ),
                rot_x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=3,
                    magnitude=0.3,
                ),
                rot_y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=4,
                    magnitude=0.5,
                ),
                rot_z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    doc="",
                    axis=5,
                    magnitude=0.7,
                ),
            ),
        },
    )

    control = control_cfg.class_type(env, control_cfg)

    pose_mapping = next(mapping for _, mapping in control._action_mappings if isinstance(mapping, JoystickPoseMapping))
    x_mapping = pose_mapping._x
    y_mapping = pose_mapping._y
    z_mapping = pose_mapping._z
    rot_x_mapping = pose_mapping._rot_x
    rot_y_mapping = pose_mapping._rot_y
    rot_z_mapping = pose_mapping._rot_z
    assert isinstance(x_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(y_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(z_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(rot_x_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(rot_y_mapping, JoystickScalarActionAnalogMapping)
    assert isinstance(rot_z_mapping, JoystickScalarActionAnalogMapping)

    # Mock move some of the axes.
    monkeypatch.setattr(x_mapping._joystick, "get_axis", lambda _: 1.0)
    monkeypatch.setattr(z_mapping._joystick, "get_axis", lambda _: 1.0)
    monkeypatch.setattr(rot_y_mapping._joystick, "get_axis", lambda _: 1.0)

    action_initial_position = (1.2, 3.4, 5.6)
    action_initial_rotation = (0.0, 0.11, 0.0)
    action_scale = 0.5
    assert control.get_action() == pytest.approx(
        (
            action_initial_position[0] / action_scale + 3.0,
            action_initial_position[1] / action_scale,
            action_initial_position[2] / action_scale + 7.0,
            action_initial_rotation[0] / action_scale,
            action_initial_rotation[1] / action_scale + 0.5,
            action_initial_rotation[2] / action_scale,
        )
    )
