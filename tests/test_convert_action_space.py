import importlib.util
import math
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for action-space conversion tests.")
pytest.importorskip("agxSDK", reason="AGX Dynamics bindings are required for action-space conversion tests.")

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePoseAction
from agxcave.agxenvs.mdp.actions.tool_rotation import invert_relative_tool_rotation, resolve_relative_tool_rotation
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxrl.lerobot import convert_spaces
from agxcave.agxrl.lerobot.convert_spaces import FromJointSpaceConverter, FromTaskSpaceConverter

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts/imitation_learning/convert_action_space.py"
_SPEC = importlib.util.spec_from_file_location("convert_action_space", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
convert_action_space = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(convert_action_space)


def test_recompute_converted_stats_preserves_recorded_depth_units(tmp_path):
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.io_utils import load_stats

    meters_key = "observation.images.depth_m"
    millimeters_key = "observation.images.depth_mm"
    depth_feature = {"dtype": "image", "shape": (1, 8, 8), "names": ["channel", "height", "width"]}
    features = {
        meters_key: {**depth_feature, "info": {"is_depth_map": True, "depth_unit": "m"}},
        millimeters_key: {**depth_feature, "info": {"is_depth_map": True, "depth_unit": "mm"}},
        "action": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
    }
    repo_id = "agx/depth_conversion"
    root = tmp_path / "depth_conversion"
    dataset = LeRobotDataset.create(repo_id=repo_id, root=root, fps=10, features=features, use_videos=False)
    try:
        dataset.add_frame(
            {
                meters_key: np.full((8, 8, 1), 2.0, dtype=np.float32),
                millimeters_key: np.full((8, 8, 1), 1500, dtype=np.uint16),
                "action": np.array([1.0], dtype=np.float32),
                "task": "convert action",
            }
        )
        dataset.save_episode()
    finally:
        dataset.finalize()

    original_stats = load_stats(root)
    assert original_stats is not None
    convert_action_space._rewrite_action_parquets(
        root, lambda action: action * 2, expected_action_dim=1, use_state=False
    )

    convert_action_space._recompute_converted_stats(root, repo_id)

    converted_stats = load_stats(root)
    assert converted_stats is not None
    np.testing.assert_equal(converted_stats[meters_key], original_stats[meters_key])
    np.testing.assert_equal(converted_stats[millimeters_key], original_stats[millimeters_key])
    np.testing.assert_array_equal(converted_stats["action"]["mean"], [2.0])


@dataclass
class _ConverterEnv:
    scene: InteractiveScene
    device: str = "cpu"


@pytest.fixture()
def panda_conversion_env(sim_ctx) -> Generator[_ConverterEnv, None, None]:
    from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
    from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
    from agxcave.agxenvs.scene import InteractiveSceneCfg
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot: AssetBaseCfg = FRANKA_PANDA_CFG

    with CleanupStack() as cleanup:
        scene = InteractiveScene(cfg=SceneCfg(), sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        scene.reset()
        yield _ConverterEnv(scene=scene)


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


def test_resolve_action_term_slice_uses_active_term_dimensions():
    action_manager = SimpleNamespace(
        active_terms=("gripper_action", "arm_action", "tool_action"),
        action_term_dim=(1, 6, 2),
    )

    assert convert_action_space._resolve_action_term_slice(action_manager, "arm_action") == slice(1, 7)


def test_resolve_action_term_slice_rejects_inactive_term():
    action_manager = SimpleNamespace(active_terms=("arm_action",), action_term_dim=(6,))

    with pytest.raises(ValueError, match="Action term 'tool_action' is not active"):
        convert_action_space._resolve_action_term_slice(action_manager, "tool_action")


def test_validate_action_layout_rejects_dataset_shape_that_does_not_match_task():
    features = {"action": {"shape": [7]}}
    action_manager = SimpleNamespace(total_action_dim=8)

    with pytest.raises(ValueError, match="Dataset action shape.*does not match source task action shape"):
        convert_action_space._validate_action_layout(features, action_manager)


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
    from agxcave.agxenvs.mdp.actions.actions_cfg import JointPositionActionCfg, TaskSpacePositionActionCfg
    from agxcave.agxenvs.utils import parse_cfg

    source_action_cfg = JointPositionActionCfg(asset_name="robot", joint_names=("joint_1", "joint_2"))
    target_action_cfg = TaskSpacePositionActionCfg(asset_name="robot", chain_name="arm")
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=target_action_cfg)),
    )

    with pytest.raises(ValueError, match="joint_to_ee requires a TaskSpacePoseActionCfg target"):
        convert_action_space._parse_new_action_space_from_task(
            "agxcave/position-task",
            "arm_action",
            "joint_to_ee",
            source_action_cfg,
            None,
            None,
        )


def test_ee_to_joint_rejects_task_space_target(monkeypatch):
    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg
    from agxcave.agxenvs.utils import parse_cfg

    source_action_cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm")
    target_action_cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm")
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=target_action_cfg)),
    )

    with pytest.raises(ValueError, match="ee_to_joint requires a JointPositionActionCfg target"):
        convert_action_space._parse_new_action_space_from_task(
            "agxcave/pose-task",
            "arm_action",
            "ee_to_joint",
            source_action_cfg,
            None,
            None,
        )


def test_absolute_relative_conversion_rejects_different_target_action_family(monkeypatch):
    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg, TaskSpacePositionActionCfg
    from agxcave.agxenvs.utils import parse_cfg

    source_action_cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm")
    target_action_cfg = TaskSpacePositionActionCfg(asset_name="robot", chain_name="arm")
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=target_action_cfg)),
    )

    with pytest.raises(ValueError, match="abs_to_rel requires matching source and target action config types"):
        convert_action_space._parse_new_action_space_from_task(
            "agxcave/position-task",
            "arm_action",
            "abs_to_rel",
            source_action_cfg,
            None,
            None,
        )


def test_absolute_relative_conversion_rejects_different_joint_dimensions(monkeypatch):
    from agxcave.agxenvs.mdp.actions.actions_cfg import JointPositionActionCfg
    from agxcave.agxenvs.utils import parse_cfg

    source_action_cfg = JointPositionActionCfg(asset_name="robot", joint_names=("joint_1", "joint_2"))
    target_action_cfg = JointPositionActionCfg(asset_name="robot", joint_names=("joint_1",))
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=target_action_cfg)),
    )

    with pytest.raises(ValueError, match="rel_to_abs requires matching source and target action dimensions"):
        convert_action_space._parse_new_action_space_from_task(
            "agxcave/joint-task",
            "arm_action",
            "rel_to_abs",
            source_action_cfg,
            None,
            None,
        )


def test_task_space_pose_uses_rel_init_joint_positions_for_forward_kinematics():
    class Affine:
        def inv_map_position(self, value):
            return value

    captured_q = None

    def compute_fk_b(q):
        nonlocal captured_q
        captured_q = q
        return "quaternion", "position"

    converter = cast(Any, object.__new__(FromTaskSpaceConverter))
    converter._joint_names = ("joint_1", "joint_2")
    converter._joints = {name: SimpleNamespace(affine=Affine()) for name in converter.joint_names}
    converter._asset = SimpleNamespace(
        cfg=SimpleNamespace(init_state=SimpleNamespace(joint_pos={"joint_1": 10.0, "joint_2": 20.0}))
    )
    converter._chain = SimpleNamespace(compute_FK_b=compute_fk_b)

    position, quaternion, joint_state = converter._get_pose_and_joint_state([1.0, 2.0, 3.0], "rel_init_joint_pos")

    assert captured_q == joint_state == [11.0, 22.0]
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
    env = cast(ManagerBasedEnv, SimpleNamespace())

    result = convert_spaces.create_action_space_converter(
        "agxcave/test",
        env,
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
        convert_spaces.create_action_space_converter("agxcave/test", cast(ManagerBasedEnv, SimpleNamespace()))


def test_converter_factory_rejects_missing_action_term(monkeypatch):
    from agxcave.agxenvs.utils import parse_cfg

    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace()),
    )

    with pytest.raises(RuntimeError, match="Action term 'arm_action'.*unsupported config type missing"):
        convert_spaces.create_action_space_converter("agxcave/test", cast(ManagerBasedEnv, SimpleNamespace()))


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        ({"observation.action_history": {"names": None}}, "observation.action_history"),
        ({"observation.policy": {"names": ["joint_pos_0", "actions_0"]}}, "observation.policy"),
        ({"observation.policy": {"names": ["joint_pos_0", "last_actions_0"]}}, "observation.policy"),
        ({"observation.state": {"names": ["joint_pos_0"]}, "action": {"names": ["actions_0"]}}, None),
    ],
)
def test_warn_if_previous_action_observations(features, expected, caplog):
    convert_action_space._warn_if_previous_action_observations(features)

    if expected is None:
        assert not caplog.records
    else:
        assert len(caplog.records) == 1
        assert expected in caplog.text
        assert "source action space" in caplog.text


def test_dataset_action_space_and_absolute_relative_round_trips(tmp_path, panda_conversion_env):
    """Joint-space dataset actions survive joint -> EE -> joint conversion."""
    from lerobot.datasets import LeRobotDataset

    from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
    from agxcave.agxenvs.mdp.actions.actions_cfg import (
        JointPositionActionCfg,
        TaskSpacePoseActionCfg,
        TaskSpacePositionActionCfg,
    )

    env = panda_conversion_env
    arm_joint_names = FRANKA_PANDA_CFG.joint_names[:7]
    joint_to_ee = FromJointSpaceConverter(
        JointPositionActionCfg(asset_name="robot", joint_names=arm_joint_names),
        env,
    )
    ee_to_joint = FromTaskSpaceConverter(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
        ),
        env,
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

    joint_relative_action = joint_to_ee.absolute_to_relative_action(
        joint_actions[1].tolist(), joint_actions[0].tolist()
    )
    joint_absolute_action = joint_to_ee.relative_to_absolute_action(joint_relative_action, joint_actions[0].tolist())
    np.testing.assert_allclose(joint_absolute_action, joint_actions[1], atol=1e-6)

    ee_relative_action = ee_to_joint.absolute_to_relative_action(ee_actions[1].tolist(), joint_actions[0].tolist())
    ee_absolute_action = ee_to_joint.relative_to_absolute_action(ee_relative_action, joint_actions[0].tolist())
    np.testing.assert_allclose(ee_absolute_action, ee_actions[1], atol=2e-5)

    scaled_ee_converter = FromTaskSpaceConverter(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            use_relative_targets=False,
        ),
        env,
        converted_action_scale=0.5,
    )
    scaled_relative_action = np.asarray([0.02, -0.03, 0.01, 0.04, -0.02, 0.03], dtype=np.float32)
    scaled_absolute_action = scaled_ee_converter.relative_to_absolute_action(
        scaled_relative_action.tolist(), joint_actions[0].tolist()
    )
    scaled_round_tripped_action = scaled_ee_converter.absolute_to_relative_action(
        scaled_absolute_action, joint_actions[0].tolist()
    )
    np.testing.assert_allclose(scaled_round_tripped_action, scaled_relative_action, atol=2e-5)

    position_to_joint = FromTaskSpaceConverter(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
        ),
        env,
    )
    position_action = joint_to_ee.transform_space(joint_actions[0])
    assert position_action is not None
    position_action = position_action[:3]
    converted_position_action = position_to_joint.transform_action_space(position_action, joint_actions[0].tolist())
    assert position_to_joint.action_dim == 3
    assert converted_position_action is not None
    np.testing.assert_allclose(converted_position_action, joint_actions[0], atol=2e-3)

    relative_position_action = position_to_joint.absolute_to_relative_action(position_action, joint_actions[0].tolist())
    round_tripped_position_action = position_to_joint.relative_to_absolute_action(
        relative_position_action,
        joint_actions[0].tolist(),
    )
    np.testing.assert_allclose(round_tripped_position_action, position_action, atol=2e-5)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("absolute_to_relative_action", [1.0, 2.5, 4.0, -0.5, -0.5, -0.5]),
        ("relative_to_absolute_action", [2.0, 4.5, 7.0, -0.5, -0.5, -0.5]),
    ],
)
def test_ee_absolute_relative_conversion_applies_source_and_target_scales(operation, expected):
    agx = pytest.importorskip("agx", reason="AGX Dynamics bindings are required for action-space conversion tests.")

    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg

    converter = cast(Any, object.__new__(FromTaskSpaceConverter))
    converter.cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm")
    converter._joint_names = ()
    converter._raw_actions = torch.zeros(6)
    converter._processed_actions = torch.zeros(6)
    converter._scale = torch.full((6,), 2.0)
    converter._converted_action_scale = [0.5] * 6
    converter._converted_action_offset = [0.25] * 6
    converter._get_pose_and_joint_state = lambda state, init_guess_type: (agx.Vec3(0.25, 0.5, 0.75), agx.Quat(), [])

    converted = getattr(converter, operation)([0.5, 1.0, 1.5, 0.0, 0.0, 0.0], [])

    np.testing.assert_allclose(converted, expected, atol=1e-6)


@pytest.mark.parametrize("tilt_frame", ["ee", "base", "heading"])
def test_pose_conversion_matches_live_action_in_each_tilt_frame(panda_conversion_env, monkeypatch, tilt_frame):
    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg
    from agxcave.agxenvs.utils import parse_cfg

    env = cast(ManagerBasedEnv, panda_conversion_env)
    relative_cfg = TaskSpacePoseActionCfg(
        asset_name="robot",
        chain_name="arm",
        scale=0.5,
        action_bounds=(-0.35, 0.35),
        use_relative_targets=True,
        tilt_frame=tilt_frame,
    )
    absolute_cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm", scale=0.25)
    live_relative = TaskSpacePoseAction(relative_cfg, env)
    live_absolute = TaskSpacePoseAction(absolute_cfg, env)
    q = live_relative._get_current_q()
    q[0] += 0.6
    state = convert_spaces._apply_affine_map(q, live_relative._joints)
    monkeypatch.setattr(live_relative, "_get_current_q", lambda: q)
    command = [0.02, -0.01, 0.03, 0.3, -0.18, 0.26, -1.0]

    live_relative.process_actions(torch.tensor(command[:6]))
    expected_rotation, expected_position = live_relative._target

    to_absolute = FromTaskSpaceConverter(relative_cfg, env, converted_action_scale=absolute_cfg.scale)
    absolute = to_absolute.relative_to_absolute_action(command, state)
    assert absolute[-1] == command[-1]
    live_absolute.process_actions(torch.tensor(absolute[:6]))
    actual_rotation, actual_position = live_absolute._target
    np.testing.assert_allclose(np.asarray(actual_position), np.asarray(expected_position), atol=1e-6)
    assert abs(np.dot(np.asarray(actual_rotation), np.asarray(expected_rotation))) == pytest.approx(1.0, abs=1e-7)

    # The source absolute task has the default EE frame. The CLI must take the relative frame from the target.
    monkeypatch.setattr(
        parse_cfg,
        "parse_env_cfg",
        lambda *args, **kwargs: SimpleNamespace(actions=SimpleNamespace(arm_action=relative_cfg)),
    )
    scale, offset, target_tilt_frame, target_action_bounds = convert_action_space._parse_new_action_space_from_task(
        "agxcave/relative-target", "arm_action", "abs_to_rel", absolute_cfg, None, None
    )
    assert target_tilt_frame == tilt_frame
    assert target_action_bounds == relative_cfg.action_bounds
    to_relative = FromTaskSpaceConverter(
        absolute_cfg, env, converted_action_scale=scale, converted_action_offset=offset or 0.0
    )
    processor = convert_action_space._resolve_processor(
        to_relative, "abs_to_rel", target_tilt_frame=target_tilt_frame, target_action_bounds=target_action_bounds
    )
    recovered = processor(absolute, state)
    np.testing.assert_allclose(recovered, command, atol=1e-5)


@pytest.mark.parametrize("tilt_frame", ["base", "heading"])
def test_half_turn_absolute_target_has_finite_relative_components(tilt_frame):
    import agx

    current = agx.Quat()
    target = agx.Quat(math.pi, agx.Vec3(1.0, 0.0, 0.0))
    heading = 0.6
    limits = np.full(3, math.pi)
    delta = invert_relative_tool_rotation(current, target, tilt_frame, heading, bounds=(-limits, limits))
    assert delta is not None
    actual = resolve_relative_tool_rotation(current, delta, tilt_frame, heading)
    assert np.isfinite(np.asarray(delta)).all()
    assert abs(np.dot(np.asarray(target), np.asarray(actual))) == pytest.approx(1.0, abs=1e-7)


@pytest.fixture
def require_analytic_rotation(monkeypatch):
    def unexpected_solve(*args):
        pytest.fail("Full turns about the original axes should give a valid analytic solution.")

    monkeypatch.setattr("agxcave.agxenvs.mdp.actions.tool_rotation._solve_bounded_rotation", unexpected_solve)


@pytest.mark.usefixtures("require_analytic_rotation")
@pytest.mark.parametrize("tilt_frame", ["ee", "base", "heading"])
def test_inverse_uses_equivalent_positive_turn_before_numerical_solve(tilt_frame):
    import agx

    current = agx.Quat()
    target = agx.Quat(math.radians(-10), agx.Vec3(0, 0, 1))
    bounds = (np.zeros(3), np.full(3, math.tau))
    delta = invert_relative_tool_rotation(current, target, tilt_frame, bounds=bounds)
    assert delta is not None
    np.testing.assert_allclose(np.asarray(delta), [0, 0, math.radians(350)], atol=1e-10)


@pytest.mark.parametrize("tilt_frame", ["base", "heading"])
def test_inverse_recovers_equivalent_turn_near_horizontal_pose(tilt_frame):
    import agx

    current = agx.Quat(math.radians(89.99), agx.Vec3(0, 1, 0))
    target = resolve_relative_tool_rotation(current, agx.Vec3(0, 0, math.radians(-10)), tilt_frame)
    # With tilt fixed and only positive turns allowed, the only solution is +350 degrees.
    bounds = (np.zeros(3), np.array([0.0, 0.0, math.tau]))
    delta = invert_relative_tool_rotation(current, target, tilt_frame, bounds=bounds)
    assert delta is not None
    np.testing.assert_allclose(np.asarray(delta), [0, 0, math.radians(350)], atol=1e-10)


@pytest.mark.usefixtures("require_analytic_rotation")
@pytest.mark.parametrize("tilt_frame", ["ee", "base", "heading"])
def test_inverse_wraps_about_the_original_rotation_axis(tilt_frame):
    import agx

    current = agx.Quat(0.4, agx.Vec3(0, 1, 0))
    heading = 0.6
    if tilt_frame == "ee":
        axis = np.array([1.0, 2.0, -2.0]) / 3
        original = axis * 0.3
        expected = axis * (0.3 - 2 * math.tau)
    else:
        axis = np.array([0.6, -0.8])
        original = np.append(axis * 0.3, -0.2)
        expected = np.append(axis * (0.3 - 2 * math.tau), math.tau - 0.2)
    target = resolve_relative_tool_rotation(current, agx.Vec3(*original.tolist()), tilt_frame, heading)
    bounds = (expected - 0.01, expected + 0.01)
    delta = invert_relative_tool_rotation(current, target, tilt_frame, heading, bounds=bounds)
    assert delta is not None
    np.testing.assert_allclose(np.asarray(delta), expected, atol=1e-10)
    actual = resolve_relative_tool_rotation(current, delta, tilt_frame, heading)
    assert abs(np.dot(np.asarray(target), np.asarray(actual))) == pytest.approx(1.0, abs=1e-10)


def test_inverse_rejects_full_turn_on_only_one_component_of_a_tilt():
    import agx

    current = agx.Quat()
    target = resolve_relative_tool_rotation(current, agx.Vec3(0.3, 0.4, 0), "base")
    invalid = np.array([0.3 + math.tau, 0.4, 0])
    bounds = (invalid - 0.01, invalid + 0.01)
    assert invert_relative_tool_rotation(current, target, "base", bounds=bounds) is None


def test_pose_rotation_bounds_apply_scale_sign_and_offset_per_axis():
    low, high = convert_spaces._rotation_bounds_in_radians(
        (-0.1, 0.2), scale=[1, 1, 1, -0.5, 0.25, 2.0], offset=[0, 0, 0, 0.03, -0.01, 0.1]
    )
    np.testing.assert_allclose(low, [-0.07, -0.035, -0.1])
    np.testing.assert_allclose(high, [0.08, 0.04, 0.5])


@pytest.mark.parametrize("tilt_frame", ["base", "heading"])
@pytest.mark.parametrize("turn", [0.0, 0.01])
def test_absolute_to_relative_handles_nearly_horizontal_rotations_within_target_bounds(tilt_frame, turn):
    import agx

    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg
    from agxcave.agxenvs.utils import agx_math

    heading = 0.6
    z_axis = agx.Vec3(0, 0, 1)
    current = cast(
        agx.Quat, agx.Quat(0.39, z_axis) * agx.Quat(math.pi / 2 + 1e-8, agx.Vec3(0, 1, 0)) * agx.Quat(0.73, z_axis)
    )
    target = resolve_relative_tool_rotation(current, agx.Vec3(0, 0, turn), tilt_frame, heading)
    angle, axis = agx_math.angle_axis_from(target)
    absolute = np.asarray([0, 0, 0, *(axis * angle)], dtype=np.float32)

    converter = cast(Any, object.__new__(FromTaskSpaceConverter))
    converter.cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm")
    converter._raw_actions = torch.zeros(6)
    converter._processed_actions = torch.zeros(6)
    converter._scale = torch.ones(6)
    converter._converted_action_scale = [1.0, 1.0, 1.0, -0.5, 0.5, 0.5]
    converter._converted_action_offset = 0.0
    converter._get_pose_and_joint_state = lambda state, init_guess_type: (agx.Vec3(), current, [heading])
    processor = convert_action_space._resolve_processor(
        converter, "abs_to_rel", target_tilt_frame=tilt_frame, target_action_bounds=(-0.1, 0.1)
    )
    converted = processor(absolute.tolist())
    rotation_action = np.asarray(converted[3:6])
    assert np.linalg.norm(rotation_action) <= 2 * turn + 1e-5
    assert np.all(np.abs(rotation_action) <= 0.1)
    angles = agx.Vec3(*(rotation_action * np.asarray(converter._converted_action_scale[3:])).tolist())
    actual = resolve_relative_tool_rotation(current, angles, tilt_frame, heading)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(target), rtol=0, atol=5e-7)

    fixed_processor = convert_action_space._resolve_processor(
        converter, "abs_to_rel", target_tilt_frame=tilt_frame, target_action_bounds=(0.0, 0.0)
    )
    if turn:
        with pytest.raises(convert_spaces.UnrepresentableRotationError, match="destination rotation action bounds"):
            fixed_processor(absolute.tolist())
    else:
        assert fixed_processor(absolute.tolist()) == [0.0] * 6


def test_unrepresentable_rotation_uses_recorded_pose_and_reports_failing_frame(tmp_path):
    parquet_path = tmp_path / "data/chunk-000/file-000.parquet"
    parquet_path.parent.mkdir(parents=True)
    convert_action_space.pd.DataFrame(
        {"index": [12], "episode_index": [3], "action": [[0.0] * 6], "observation.state": [[0.0] * 6]}
    ).to_parquet(parquet_path)

    def convert_pose(action, state):
        assert state is not None
        raise convert_spaces.UnrepresentableRotationError("Could not match the target orientation within bounds.")

    with pytest.raises(RuntimeError, match="frame index 12.*within bounds"):
        convert_action_space._rewrite_action_parquets(tmp_path, convert_pose, expected_action_dim=6)
    assert convert_action_space._rewrite_action_parquets(
        tmp_path, convert_pose, expected_action_dim=6, drop_failed_episodes=True
    ) == {3}


@pytest.mark.parametrize(
    ("command_type", "constrain_orientation", "method_type"),
    [
        ("pose", True, "differential"),
        ("pose", True, "position"),
        ("position", True, "differential"),
        ("position", False, "differential"),
        ("position", True, "position"),
    ],
)
def test_task_space_converter_initializes_and_solves_full_pose(
    panda_conversion_env, monkeypatch, command_type, constrain_orientation, method_type
):
    import agx

    from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg, TaskSpacePositionActionCfg
    from agxcave.agxenvs.mdp.actions.ik_methods_cfg import DifferentialIKMethodCfg, PositionIKMethodCfg

    method = PositionIKMethodCfg() if method_type == "position" else DifferentialIKMethodCfg()
    if command_type == "position":
        cfg = TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            method=method,
            constrain_orientation=constrain_orientation,
        )
    else:
        cfg = TaskSpacePoseActionCfg(asset_name="robot", chain_name="arm", scale=1.0, method=method)
    converter = FromTaskSpaceConverter(cfg, panda_conversion_env)
    q = converter._get_current_q()
    seed_rotation, _ = converter._chain.compute_FK_b(q)
    captured = {}

    def solve_pose(*, q_current, target_pose):
        captured["pose"] = target_pose
        return list(q_current)

    monkeypatch.setattr(converter._chain, "compute_IK_b", solve_pose)
    command = [0.4, 0.1, 0.3] + ([0.0] * 3 if command_type == "pose" else [])
    result = converter.transform_action_space([*command, 0.7])

    assert result == pytest.approx([*convert_spaces._apply_affine_map(q, converter._joints), 0.7])
    rotation, position = captured["pose"]
    assert list(position) == pytest.approx(command[:3])
    expected_rotation = seed_rotation if command_type == "position" else agx.Quat()
    assert abs((rotation.inverse() * expected_rotation).getAngle()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("absolute_to_relative_action", [1.5, 1.25]),
        ("relative_to_absolute_action", [9.5, 0.25]),
    ],
)
def test_joint_absolute_relative_conversion_applies_source_and_target_transforms(operation, expected):
    converter = cast(Any, object.__new__(FromJointSpaceConverter))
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
    converter = cast(Any, object.__new__(FromJointSpaceConverter))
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
    converter = cast(Any, object.__new__(FromJointSpaceConverter))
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
        use_last_converted_action_as_seed=False,
    )

    assert result == [0.6, 0.7]
    assert calls == [([1.0, 2.0], [0.3, 0.4], {})]


def test_process_action_term_reconstructs_nonleading_term_and_slices_action_seed():
    calls = []

    def processor(action, context, *, init_guess_type):
        calls.append((action, context, init_guess_type))
        return [10.0, 11.0, 12.0]

    converted = convert_action_space._process_action_term(
        [0.1, 1.0, 2.0, 0.2],
        [0.3, 3.0, 4.0, 5.0, 0.4],
        processor=processor,
        source_action_slice=slice(1, 3),
        converted_action_slice=slice(1, 4),
        init_guess_type="action",
    )

    assert converted == [0.1, 10.0, 11.0, 12.0, 0.2]
    assert calls == [([1.0, 2.0], [3.0, 4.0, 5.0], "action")]


def test_process_action_term_passes_observation_state_without_slicing():
    calls = []

    def processor(action, state, *, init_guess_type):
        calls.append((action, state, init_guess_type))
        return [10.0, 11.0]

    state = [3.0, 4.0, 5.0]
    converted = convert_action_space._process_action_term(
        [0.1, 1.0, 2.0, 0.2],
        state,
        processor=processor,
        source_action_slice=slice(1, 3),
        converted_action_slice=slice(1, 3),
    )

    assert converted == [0.1, 10.0, 11.0, 0.2]
    assert calls == [([1.0, 2.0], state, "joint_pos")]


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

    converted = convert_action_space._converted_features(features, converter, operation, slice(0, action_dim))

    assert converted["action"] == {"names": expected_names, "shape": [len(expected_names)]}
    assert converted["observation.state"] == features["observation.state"]
    assert features["action"] == {"names": source_names, "shape": [len(source_names)]}


def test_converted_features_replaces_nonleading_action_term_in_place():
    features = {
        "action": {
            "names": ["gripper", *convert_action_space.EE_ACTION_NAMES, "tool"],
            "shape": [8],
        }
    }
    converter = SimpleNamespace(joint_names=("joint_1", "joint_2"), action_dim=6)

    converted = convert_action_space._converted_features(
        features,
        converter,
        "ee_to_joint",
        slice(1, 7),
    )

    assert converted["action"] == {
        "names": ["gripper", "joint_1", "joint_2", "tool"],
        "shape": [4],
    }
