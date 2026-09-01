import functools
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

agx = pytest.importorskip("agx", reason="AGX Dynamics bindings are required for action-space conversion tests.")
pytest.importorskip("agxSDK", reason="AGX Dynamics bindings are required for action-space conversion tests.")

from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction, TaskSpacePoseAction
from agxcave.agxrl.lerobot import convert_spaces
from agxcave.agxrl.lerobot.convert_spaces import FromJointSpaceConverter, FromTaskSpaceConverter

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts/imitation_learning/convert_action_space.py"
_SPEC = importlib.util.spec_from_file_location("convert_action_space", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
convert_action_space = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(convert_action_space)


@dataclass
class _ConverterEnv:
    scene: object
    device: str = "cpu"


def _make_panda_conversion_env(sim_ctx):
    pytest.importorskip("agx", reason="AGX Dynamics bindings are required for action-space conversion tests.")

    from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
    from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot: AssetBaseCfg = FRANKA_PANDA_CFG

    scene = InteractiveScene(cfg=SceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    return _ConverterEnv(scene=scene)


@pytest.mark.parametrize(
    ("position_mode", "expected_seed_space"),
    [
        ("rel_init", "rel_init_joint_pos"),
        ("absolute", "joint_pos"),
    ],
)
def test_joint_position_seed_type(position_mode, expected_seed_space):
    assert convert_action_space._joint_position_seed_type(position_mode) == expected_seed_space


def test_joint_position_seed_type_rejects_unsupported_mode():
    with pytest.raises(ValueError, match="Unsupported joint-position mode"):
        convert_action_space._joint_position_seed_type("unsupported")


@pytest.mark.parametrize("operation", ["ee_to_joint", "abs_to_rel", "rel_to_abs"])
def test_operations_using_observation_joint_positions_use_configured_mode(operation):
    assert convert_action_space._operation_uses_joint_position_mode(operation)


def test_joint_to_ee_does_not_use_observation_joint_positions():
    assert not convert_action_space._operation_uses_joint_position_mode("joint_to_ee")


def test_task_space_converter_uses_common_task_space_action_base():
    assert issubclass(FromTaskSpaceConverter, TaskSpaceAction)


@pytest.mark.parametrize(
    ("source_relative", "output_relative"),
    [
        ("agx/source", "agx/source"),
        ("agx/source", "agx"),
        ("agx/source", "agx/source/converted"),
    ],
)
def test_dataset_paths_must_not_overlap(tmp_path, source_relative, output_relative):
    source_root = tmp_path / source_relative
    output_root = tmp_path / output_relative

    with pytest.raises(ValueError, match="Source and output dataset paths must not overlap"):
        convert_action_space._validate_distinct_dataset_paths(source_root, output_root)


def test_dataset_paths_allow_distinct_siblings(tmp_path):
    convert_action_space._validate_distinct_dataset_paths(
        tmp_path / "agx/source",
        tmp_path / "agx/converted",
    )


def test_joint_to_ee_rejects_task_space_position_target(monkeypatch):
    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePositionActionCfg
    from agxcave.agxenvs.utils import parse_cfg

    target_action_cfg = TaskSpacePositionActionCfg(asset_name="robot", chain_name="arm")
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=target_action_cfg)),
    )

    with pytest.raises(ValueError, match="joint_to_ee.*does not support TaskSpacePositionActionCfg"):
        convert_action_space._parse_new_action_space_from_task(
            "agxcave/position-task",
            "arm_action",
            "joint_to_ee",
            None,
            None,
        )


def test_task_space_pose_uses_rel_init_joint_positions_for_forward_kinematics():
    class Affine:
        def inv_map(self, value):
            return value

    captured_q = None

    def compute_fk_b(q):
        nonlocal captured_q
        captured_q = q
        return "quaternion", "position"

    converter = object.__new__(FromTaskSpaceConverter)
    converter._joint_names = ("joint_1", "joint_2")
    converter._joints = {name: SimpleNamespace(affine=Affine()) for name in converter.joint_names}
    converter._asset = SimpleNamespace(
        cfg=SimpleNamespace(init_state=SimpleNamespace(joint_pos={"joint_1": 10.0, "joint_2": 20.0}))
    )
    converter._chain = SimpleNamespace(compute_FK_b=compute_fk_b)

    position, quaternion = converter._get_pose([1.0, 2.0, 3.0], "rel_init_joint_pos")

    assert captured_q == [11.0, 22.0]
    assert (position, quaternion) == ("position", "quaternion")


@pytest.mark.parametrize(
    ("operation", "converter_type"),
    [
        ("ee_to_joint", FromTaskSpaceConverter),
        ("joint_to_ee", FromJointSpaceConverter),
    ],
)
def test_resolve_processor_returns_converter_operation(operation, converter_type):
    converter = object.__new__(converter_type)

    processor = convert_action_space._resolve_processor(converter, operation)

    assert processor.__self__ is converter
    assert processor.__name__ == "transform_action_space"


@pytest.mark.parametrize(
    ("operation", "converter_type"),
    [
        ("ee_to_joint", FromJointSpaceConverter),
        ("joint_to_ee", FromTaskSpaceConverter),
    ],
)
def test_resolve_processor_rejects_mismatched_source_space(operation, converter_type):
    converter = object.__new__(converter_type)

    with pytest.raises(RuntimeError, match="cannot be converted"):
        convert_action_space._resolve_processor(converter, operation)


def test_resolve_processor_rejects_unsupported_operation():
    with pytest.raises(ValueError, match="Operation unsupported is not a valid choice"):
        convert_action_space._resolve_processor(SimpleNamespace(), "unsupported")


@pytest.mark.parametrize(
    ("operation", "method_name"),
    [
        ("abs_to_rel", "absolute_to_relative_action"),
        ("rel_to_abs", "relative_to_absolute_action"),
    ],
)
def test_resolve_processor_returns_absolute_relative_converter_operation(operation, method_name):
    converter = object.__new__(FromJointSpaceConverter)

    processor = convert_action_space._resolve_processor(converter, operation)

    assert processor.__self__ is converter
    assert processor.__name__ == method_name


@pytest.mark.parametrize(
    ("cfg_type", "cfg_kwargs", "converter_name"),
    [
        ("JointPositionActionCfg", {"joint_names": ("joint_1",)}, "FromJointSpaceConverter"),
        ("TaskSpacePositionActionCfg", {"chain_name": "arm"}, "FromTaskSpaceConverter"),
        ("TaskSpacePoseActionCfg", {"chain_name": "arm"}, "FromTaskSpaceConverter"),
    ],
)
def test_converter_factory_selects_converter_from_task_action_config(monkeypatch, cfg_type, cfg_kwargs, converter_name):
    from agxcave.agxenvs.mdp.actions import actions_cfg
    from agxcave.agxenvs.utils import parse_cfg

    action_cfg = getattr(actions_cfg, cfg_type)(asset_name="robot", **cfg_kwargs)
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(custom_action=action_cfg)),
    )
    converter = object()
    captured_kwargs = None

    def create_converter(**kwargs):
        nonlocal captured_kwargs
        captured_kwargs = kwargs
        return converter

    monkeypatch.setattr(convert_spaces, converter_name, create_converter)
    env = SimpleNamespace()

    result = convert_spaces.create_action_space_converter(
        "agxcave/test",
        env,  # type: ignore
        action_term="custom_action",
        converted_action_scale=0.5,
        converted_action_offset=0.25,
    )

    assert result is converter
    assert captured_kwargs == {
        "cfg": action_cfg,
        "env": env,
        "converted_action_scale": 0.5,
        "converted_action_offset": 0.25,
    }


@pytest.mark.parametrize(
    ("cfg_type", "cfg_kwargs"),
    [
        ("JointVelocityActionCfg", {"joint_names": ("joint_1",)}),
        ("JointEffortActionCfg", {"joint_names": ("joint_1",)}),
        ("TaskSpaceActionCfg", {"chain_name": "arm", "command_type": "position"}),
    ],
)
def test_converter_factory_rejects_unsupported_action_configs(monkeypatch, cfg_type, cfg_kwargs):
    from agxcave.agxenvs.mdp.actions import actions_cfg
    from agxcave.agxenvs.utils import parse_cfg

    unsupported_cfg = getattr(actions_cfg, cfg_type)(asset_name="robot", **cfg_kwargs)
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=unsupported_cfg)),
    )
    with pytest.raises(RuntimeError, match=rf"unsupported config type {cfg_type}"):
        convert_spaces.create_action_space_converter("agxcave/test", SimpleNamespace())  # type: ignore


def test_converter_factory_rejects_missing_action_term(monkeypatch):
    from agxcave.agxenvs.utils import parse_cfg

    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace()),
    )

    with pytest.raises(RuntimeError, match="Action term 'arm_action'.*unsupported config type missing"):
        convert_spaces.create_action_space_converter("agxcave/test", SimpleNamespace())  # type: ignore


def test_dataset_action_space_and_absolute_relative_round_trips(tmp_path, sim_ctx):
    """Joint-space dataset actions survive joint -> EE -> joint conversion."""
    from lerobot.datasets import LeRobotDataset

    from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
    from agxcave.agxenvs.mdp.actions.actions_cfg import (
        JointPositionActionCfg,
        TaskSpacePoseActionCfg,
        TaskSpacePositionActionCfg,
    )

    env = _make_panda_conversion_env(sim_ctx)
    arm_joint_names = FRANKA_PANDA_CFG.joint_names[:7]
    joint_to_ee = FromJointSpaceConverter(
        JointPositionActionCfg(asset_name="robot", joint_names=arm_joint_names),
        env,  # type: ignore
    )
    ee_to_joint = FromTaskSpaceConverter(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
        ),
        env,  # type: ignore
    )

    joint_actions = np.asarray(
        [
            [0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741],
            [0.02, -0.55, -0.02, -2.79, 0.02, 3.02, 0.73],
        ],
        dtype=np.float32,
    )
    dataset_root = tmp_path / "round_trip"
    dataset = LeRobotDataset.create(
        repo_id="agx/round_trip",
        root=dataset_root,
        fps=10,
        use_videos=False,
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": (len(arm_joint_names),),
                "names": list(arm_joint_names),
            },
            "action": {
                "dtype": "float32",
                "shape": (len(arm_joint_names),),
                "names": list(arm_joint_names),
            },
        },
    )
    for joint_action in joint_actions:
        dataset.add_frame(
            {
                "observation.state": joint_action,
                "action": joint_action,
                "task": "round trip",
            }
        )
    dataset.save_episode()
    dataset.finalize()

    convert_action_space._rewrite_action_parquets(
        dataset_root,
        lambda action, state: joint_to_ee.transform_action_space(action),
        expected_action_dim=6,
    )
    ee_actions = np.asarray(
        convert_action_space.pd.read_parquet(next((dataset_root / "data").glob("*/*.parquet")))["action"].tolist(),
        dtype=np.float32,
    )
    convert_action_space._rewrite_action_parquets(
        dataset_root,
        ee_to_joint.transform_action_space,
        expected_action_dim=len(arm_joint_names),
    )
    round_tripped_actions = np.asarray(
        convert_action_space.pd.read_parquet(next((dataset_root / "data").glob("*/*.parquet")))["action"].tolist(),
        dtype=np.float32,
    )

    np.testing.assert_allclose(round_tripped_actions, joint_actions, atol=2e-3)

    joint_relative_action = joint_to_ee.absolute_to_relative_action(joint_actions[1], joint_actions[0])
    joint_absolute_action = joint_to_ee.relative_to_absolute_action(joint_relative_action, joint_actions[0])
    np.testing.assert_allclose(joint_absolute_action, joint_actions[1], atol=1e-6)

    ee_relative_action = ee_to_joint.absolute_to_relative_action(ee_actions[1], joint_actions[0])
    ee_absolute_action = ee_to_joint.relative_to_absolute_action(ee_relative_action, joint_actions[0])
    np.testing.assert_allclose(ee_absolute_action, ee_actions[1], atol=2e-5)

    scaled_ee_converter = FromTaskSpaceConverter(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            use_relative_targets=False,
        ),
        env,  # type: ignore
        converted_action_scale=0.5,
    )
    scaled_relative_action = np.asarray([0.02, -0.03, 0.01, 0.04, -0.02, 0.03], dtype=np.float32)
    scaled_absolute_action = scaled_ee_converter.relative_to_absolute_action(scaled_relative_action, joint_actions[0])
    scaled_round_tripped_action = scaled_ee_converter.absolute_to_relative_action(
        scaled_absolute_action, joint_actions[0]
    )
    np.testing.assert_allclose(scaled_round_tripped_action, scaled_relative_action, atol=2e-5)

    position_to_joint = FromTaskSpaceConverter(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
        ),
        env,  # type: ignore
    )
    position_action = joint_to_ee.transform_space(joint_actions[0])[:3]
    converted_position_action = position_to_joint.transform_action_space(position_action, joint_actions[0])
    assert position_to_joint.action_dim == 3
    np.testing.assert_allclose(converted_position_action, joint_actions[0], atol=2e-3)

    relative_position_action = position_to_joint.absolute_to_relative_action(position_action, joint_actions[0])
    round_tripped_position_action = position_to_joint.relative_to_absolute_action(
        relative_position_action,
        joint_actions[0],
    )
    np.testing.assert_allclose(round_tripped_position_action, position_action, atol=2e-5)


@pytest.mark.parametrize(
    ("arm_dof", "gripper_state"),
    [
        (7, 0.2),  # Franka
        (6, 0.1),  # GoFa
    ],
)
def test_ee_absolute_relative_conversion_preserves_extra_action(arm_dof, gripper_state):
    converter = object.__new__(FromTaskSpaceConverter)
    converter.cfg = SimpleNamespace(class_type=TaskSpacePoseAction)
    converter._joint_names = tuple(f"joint_{index}" for index in range(arm_dof))
    converter._raw_actions = torch.zeros(6)
    converter._processed_actions = torch.zeros(6)
    converter._scale = torch.ones(6)
    converter._converted_action_scale = 1.0
    converter._converted_action_offset = 0.0

    def get_pose(state, init_guess_type):
        assert init_guess_type == "joint_pos"
        return agx.Vec3(), agx.Quat()

    converter._get_pose = get_pose
    absolute_action = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.6]
    state = [float(index + 1) for index in range(arm_dof)] + [gripper_state]

    relative_action = converter.absolute_to_relative_action(absolute_action, state)
    round_tripped_action = converter.relative_to_absolute_action(relative_action, state)

    assert relative_action[6] == pytest.approx(0.6)
    np.testing.assert_allclose(round_tripped_action, absolute_action, atol=1e-6)


@pytest.mark.parametrize("state", [None, [0.0] * 7])
def test_ee_extra_action_conversion_does_not_require_extra_state(state):
    converter = object.__new__(FromTaskSpaceConverter)
    converter.cfg = SimpleNamespace(class_type=TaskSpacePoseAction)
    converter._joint_names = tuple(f"joint_{index}" for index in range(7))
    converter._raw_actions = torch.zeros(6)
    converter._processed_actions = torch.zeros(6)
    converter._scale = torch.ones(6)
    converter._converted_action_scale = 1.0
    converter._converted_action_offset = 0.0

    def get_pose(state, init_guess_type):
        assert init_guess_type == "joint_pos"
        return agx.Vec3(), agx.Quat()

    converter._get_pose = get_pose

    converted = converter.absolute_to_relative_action([0.0] * 6 + [0.6], state)

    assert converted[6] == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("absolute_to_relative_action", [1.0, 2.5, 4.0, -0.5, -0.5, -0.5]),
        ("relative_to_absolute_action", [2.0, 4.5, 7.0, -0.5, -0.5, -0.5]),
    ],
)
def test_ee_absolute_relative_conversion_applies_source_and_target_scales(operation, expected):
    converter = object.__new__(FromTaskSpaceConverter)
    converter.cfg = SimpleNamespace(class_type=TaskSpacePoseAction)
    converter._joint_names = ()
    converter._raw_actions = torch.zeros(6)
    converter._processed_actions = torch.zeros(6)
    converter._scale = torch.full((6,), 2.0)
    converter._converted_action_scale = [0.5] * 6
    converter._converted_action_offset = [0.25] * 6
    converter._get_pose = lambda state, init_guess_type: (agx.Vec3(0.25, 0.5, 0.75), agx.Quat())

    converted = getattr(converter, operation)([0.5, 1.0, 1.5, 0.0, 0.0, 0.0], [])

    np.testing.assert_allclose(converted, expected, atol=1e-6)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("absolute_to_relative_action", [1.5, 1.25]),
        ("relative_to_absolute_action", [9.5, 0.25]),
    ],
)
def test_joint_absolute_relative_conversion_applies_source_and_target_transforms(operation, expected):
    converter = object.__new__(FromJointSpaceConverter)
    converter._joint_names = ("joint_1", "joint_2")
    converter._raw_actions = torch.zeros(2)
    converter._processed_actions = torch.zeros(2)
    converter._scale = torch.tensor([2.0, 0.5])
    converter._offset = torch.tensor([1.0, -1.0])
    converter._converted_action_scale = [0.5, 2.0]
    converter._converted_action_offset = [0.25, -0.5]
    converter.cfg = SimpleNamespace(clip=None)

    converted = getattr(converter, operation)([1.0, 4.0], [2.0, -1.0])

    np.testing.assert_allclose(converted, expected, atol=1e-6)


@pytest.mark.parametrize("operation", ["absolute_to_relative_action", "relative_to_absolute_action"])
def test_joint_absolute_relative_conversion_preserves_extra_action(operation):
    converter = object.__new__(FromJointSpaceConverter)
    converter._joint_names = ("joint_1", "joint_2")
    converter._raw_actions = torch.zeros(2)
    converter._processed_actions = torch.zeros(2)
    converter._scale = torch.ones(2)
    converter._offset = torch.zeros(2)
    converter._converted_action_scale = 1.0
    converter._converted_action_offset = 0.0
    converter.cfg = SimpleNamespace(clip=None)

    converted = getattr(converter, operation)([1.0, 2.0, 0.6], [0.25, 0.5])

    assert converted[2] == pytest.approx(0.6)


def test_joint_absolute_to_relative_conversion_restores_initial_joint_positions():
    converter = object.__new__(FromJointSpaceConverter)
    converter._joint_names = ("joint_1", "joint_2")
    converter._raw_actions = torch.zeros(2)
    converter._processed_actions = torch.zeros(2)
    converter._scale = 1.0
    converter._offset = 0.0
    converter._converted_action_scale = 1.0
    converter._converted_action_offset = 0.0
    converter.cfg = SimpleNamespace(clip=None)
    converter._asset = SimpleNamespace(
        cfg=SimpleNamespace(init_state=SimpleNamespace(joint_pos={"joint_1": 10.0, "joint_2": 20.0}))
    )

    converted = converter.absolute_to_relative_action(
        [11.5, 24.0],
        [1.0, 2.0],
        init_guess_type="rel_init_joint_pos",
    )

    np.testing.assert_allclose(converted, [0.5, 2.0], atol=1e-6)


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
            {"init_guess_type": "action"},
        )
    ]


def test_convert_action_uses_configured_state_seed_type():
    calls = []

    def action_processor(action, state=None, **kwargs):
        calls.append((action, state, kwargs))
        return [0.4, 0.5]

    action_processor = functools.partial(action_processor, init_guess_type="rel_init_joint_pos")
    result = convert_action_space._convert_action(
        action=[1.0, 2.0],
        action_processor=action_processor,
        last_converted_action=None,
        state=[0.3, 0.4],
        episode_index=7,
        last_episode_index=None,
    )

    assert result == [0.4, 0.5]
    assert calls == [([1.0, 2.0], [0.3, 0.4], {"init_guess_type": "rel_init_joint_pos"})]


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
            {"init_guess_type": "action"},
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
    ("operation", "source_names", "action_dim", "expected_names"),
    [
        (
            "joint_to_ee",
            ["joint_1", "joint_2", "gripper"],
            2,
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
        ),
        (
            "ee_to_joint",
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
            6,
            ["joint_1", "joint_2", "gripper"],
        ),
        (
            "ee_to_joint",
            [*convert_action_space.EE_ACTION_NAMES[:3], "gripper"],
            3,
            ["joint_1", "joint_2", "gripper"],
        ),
        (
            "abs_to_rel",
            ["joint_1", "joint_2", "gripper"],
            2,
            ["joint_1", "joint_2", "gripper"],
        ),
        (
            "rel_to_abs",
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
            6,
            [*convert_action_space.EE_ACTION_NAMES, "gripper"],
        ),
    ],
)
def test_converted_features_updates_action_names_and_shape(operation, source_names, action_dim, expected_names):
    features = {
        "action": {"names": source_names, "shape": [len(source_names)]},
        "observation.state": {"names": ["joint_pos_0"], "shape": [1]},
    }
    converter = SimpleNamespace(joint_names=("joint_1", "joint_2"), action_dim=action_dim)

    converted = convert_action_space._converted_features(features, converter, operation)

    assert converted["action"] == {"names": expected_names, "shape": [len(expected_names)]}
    assert converted["observation.state"] == features["observation.state"]
    assert features["action"] == {"names": source_names, "shape": [len(source_names)]}
