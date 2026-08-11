import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import agx

from agxcave.agxenvs.utils import agx_math
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot


_SCRIPT_PATH = Path(__file__).parents[1] / "scripts/imitation_learning/convert_action_space.py"
_SPEC = importlib.util.spec_from_file_location("convert_action_space", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
convert_action_space = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(convert_action_space)


@pytest.mark.parametrize(
    ("position_mode", "expected_seed_space"),
    [
        ("rel_init", "rel_init_joint_pos"),
        ("absolute", "joint_pos"),
    ],
)
def test_joint_position_seed_space(position_mode, expected_seed_space):
    assert convert_action_space._joint_position_seed_space(position_mode) == expected_seed_space


def test_joint_position_seed_space_rejects_unsupported_mode():
    with pytest.raises(ValueError, match="Unsupported joint-position mode"):
        convert_action_space._joint_position_seed_space("unsupported")


@pytest.mark.parametrize(
    ("operation", "processor_name"),
    [
        ("ee_to_joint", "ee_to_joint_space_action"),
        ("joint_to_ee", "joint_space_to_ee_action"),
        ("abs_to_rel", "absolute_to_relative_action"),
        ("rel_to_abs", "relative_to_absolute_action"),
    ],
)
def test_resolve_processor_returns_robot_processor(operation, processor_name):
    robot = SimpleNamespace(
        ee_to_joint_space_action=object(),
        joint_space_to_ee_action=object(),
        absolute_to_relative_action=object(),
        relative_to_absolute_action=object(),
    )
    assert convert_action_space._resolve_processor(robot, operation) is getattr(robot, processor_name)


def test_resolve_processor_rejects_unsupported_operation():
    with pytest.raises(ValueError, match="Operation unsupported is not a valid choice"):
        convert_action_space._resolve_processor(SimpleNamespace(), "unsupported")


def test_joint_action_relative_absolute_round_trip():
    robot = object.__new__(AgxCaveRobot)
    robot._actions_are_in_ee_space = False
    state = [0.2, -1.1, 0.5]
    absolute_action = [1.3, -0.4, 0.8]

    relative_action = robot.absolute_to_relative_action(absolute_action, state)
    round_trip = robot.relative_to_absolute_action(relative_action, state)

    np.testing.assert_allclose(round_trip, absolute_action)


def test_ee_action_relative_absolute_round_trip():
    robot = object.__new__(AgxCaveRobot)
    robot._actions_are_in_ee_space = True
    state = [0.2, -1.1, 0.5, 0.7, 0.8, 0.9, 0.1]
    current_ee = [0.4, -0.2, 0.6, 0.1, 0.2, -0.15]
    robot.joint_space_to_ee = lambda _state: current_ee
    absolute_action = [0.8, 0.3, -0.1, 0.25, -0.1, 0.35, 0.6]

    relative_action = robot.absolute_to_relative_action(absolute_action, state)
    round_trip = robot.relative_to_absolute_action(relative_action, state)

    np.testing.assert_allclose(round_trip[:3], absolute_action[:3], atol=1e-6)
    np.testing.assert_allclose(round_trip[6:], absolute_action[6:], atol=1e-6)
    round_trip_quat = agx_math.quat_from_angle_axis(agx.Vec3(*round_trip[3:6]))
    absolute_quat = agx_math.quat_from_angle_axis(agx.Vec3(*absolute_action[3:6]))
    np.testing.assert_allclose(tuple(round_trip_quat), tuple(absolute_quat), atol=1e-6)


def test_convert_action_prefers_previous_converted_action_within_episode():
    calls = []

    def action_processor(action, state=None, **kwargs):
        calls.append((action, state, kwargs))
        return [0.4, 0.5]

    result = convert_action_space._convert_action(
        action=[1.0, 2.0],
        action_processor=action_processor,
        last_converted_action=[0.1, 0.2],
        state=[0.3, 0.4],
        episode_index=7,
        last_episode_index=7,
        use_last_converted_action_as_seed=True,
    )

    assert result == [0.4, 0.5]
    assert calls == [
        (
            [1.0, 2.0],
            [0.1, 0.2],
            {"init_guess_space": "action"},
        )
    ]


def test_convert_action_falls_back_from_previous_action_to_state_then_current_position():
    calls = []
    responses = iter([None, None, [0.6, 0.7]])

    def action_processor(action, state=None, **kwargs):
        calls.append((action, state, kwargs))
        return next(responses)

    result = convert_action_space._convert_action(
        action=[1.0, 2.0],
        action_processor=action_processor,
        last_converted_action=[0.1, 0.2],
        state=[0.3, 0.4],
        episode_index=7,
        last_episode_index=7,
        use_last_converted_action_as_seed=True,
    )

    assert result == [0.6, 0.7]
    assert calls == [
        (
            [1.0, 2.0],
            [0.1, 0.2],
            {"init_guess_space": "action"},
        ),
        ([1.0, 2.0], [0.3, 0.4], {}),
        ([1.0, 2.0], None, {}),
    ]


def test_convert_action_does_not_reuse_previous_action_across_episodes():
    calls = []

    def action_processor(action, state=None, **kwargs):
        calls.append((action, state, kwargs))
        return [0.6, 0.7]

    result = convert_action_space._convert_action(
        action=[1.0, 2.0],
        action_processor=action_processor,
        last_converted_action=[0.1, 0.2],
        state=[0.3, 0.4],
        episode_index=8,
        last_episode_index=7,
    )

    assert result == [0.6, 0.7]
    assert calls == [([1.0, 2.0], [0.3, 0.4], {})]


@pytest.mark.parametrize(
    ("operation", "source_names", "expected_names"),
    [
        (
            "joint_to_ee",
            ["joint_1", "joint_2", "gripper"],
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
        ),
        (
            "ee_to_joint",
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
            ["joint_1", "joint_2", "gripper"],
        ),
        (
            "abs_to_rel",
            ["joint_1", "joint_2", "gripper"],
            ["joint_1", "joint_2", "gripper"],
        ),
        (
            "rel_to_abs",
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
        ),
    ],
)
def test_converted_features_updates_action_names_and_shape(operation, source_names, expected_names):
    features = {
        "action": {"names": source_names, "shape": [len(source_names)]},
        "observation.state": {"names": ["joint_pos_0"], "shape": [1]},
    }
    robot = SimpleNamespace(chain_joint_names=("joint_1", "joint_2"))

    converted = convert_action_space._converted_features(features, robot, operation)

    assert converted["action"] == {"names": expected_names, "shape": [len(expected_names)]}
    assert converted["observation.state"] == features["observation.state"]
    assert features["action"] == {"names": source_names, "shape": [len(source_names)]}
