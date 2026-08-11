import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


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


def test_convert_action_prefers_previous_converted_action_within_episode():
    calls = []

    def action_processor(action, **kwargs):
        calls.append((action, kwargs))
        return [0.4, 0.5]

    result = convert_action_space._convert_action(
        action=[1.0, 2.0],
        action_processor=action_processor,
        last_converted_action=[0.1, 0.2],
        state=[0.3, 0.4],
        episode_index=7,
        last_episode_index=7,
    )

    assert result == [0.4, 0.5]
    assert calls == [
        (
            [1.0, 2.0],
            {"init_guess": [0.1, 0.2], "init_guess_space": "action"},
        )
    ]


def test_convert_action_falls_back_from_previous_action_to_state_then_current_position():
    calls = []
    responses = iter([None, None, [0.6, 0.7]])

    def action_processor(action, **kwargs):
        calls.append((action, kwargs))
        return next(responses)

    result = convert_action_space._convert_action(
        action=[1.0, 2.0],
        action_processor=action_processor,
        last_converted_action=[0.1, 0.2],
        state=[0.3, 0.4],
        episode_index=7,
        last_episode_index=7,
    )

    assert result == [0.6, 0.7]
    assert calls == [
        (
            [1.0, 2.0],
            {"init_guess": [0.1, 0.2], "init_guess_space": "action"},
        ),
        ([1.0, 2.0], {"init_guess": [0.3, 0.4]}),
        ([1.0, 2.0], {}),
    ]


def test_convert_action_does_not_reuse_previous_action_across_episodes():
    calls = []

    def action_processor(action, **kwargs):
        calls.append((action, kwargs))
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
    assert calls == [([1.0, 2.0], {"init_guess": [0.3, 0.4]})]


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
