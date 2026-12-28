from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import numpy as np
import pytest
from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame

from agxcave.agxrl.lerobot.dataset_utils import (
    ACTION_ACCEPTANCE_ANNOTATION,
    create_or_open_dataset,
    get_features_from_env,
    merge_into_output_dataset,
    prepare_obs_for_lerobot,
)

if TYPE_CHECKING:
    from agxcave.agxenvs.managers import ObservationGroupCfg

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (2,),
        "names": ["state_0", "state_1"],
    },
    "action": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["action"],
    },
}


def _create_dataset(root, repo_id, episode_actions):
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=10,
        features=FEATURES,
        root=root,
        use_videos=False,
    )
    for action in episode_actions:
        dataset.add_frame(
            {
                "observation.state": np.array([action, action + 0.5], dtype=np.float32),
                "action": np.array([action], dtype=np.float32),
                "task": "dummy task",
            }
        )
        dataset.save_episode()
    dataset.finalize()
    return dataset


def test_create_finalize_and_reopen_dummy_lerobot_dataset(tmp_path):
    dataset = LeRobotDataset.create(
        repo_id="agx/dummy",
        fps=10,
        features=FEATURES,
        root=tmp_path / "dummy",
        use_videos=False,
    )
    dataset.add_frame(
        {
            "observation.state": np.array([0.0, 1.0], dtype=np.float32),
            "action": np.array([0.5], dtype=np.float32),
            "task": "dummy task",
        }
    )
    dataset.save_episode()
    dataset.finalize()

    reopened = LeRobotDataset(repo_id="agx/dummy", root=tmp_path / "dummy")
    reopened.finalize()


def _camera_env(observations: "ObservationGroupCfg", sensors: dict[str, SimpleNamespace]) -> SimpleNamespace:
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.managers import ObservationManager

    env = SimpleNamespace(
        device="cpu",
        scene=SimpleNamespace(assets={}, sensors=sensors),
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        action_manager=SimpleNamespace(active_terms=["action"], action_term_dim=[1], total_action_dim=1),
    )
    env.unwrapped = env
    env.observation_manager = ObservationManager({"images": observations}, cast(ManagerBasedEnv, env))
    return env


def test_image_features_inferred_from_shape():
    pytest.importorskip("agx")
    import torch

    from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp import camera_depth
    from agxcave.agxenvs.utils.configclass import configclass

    calls = []

    def image(env, channels):
        calls.append(channels)
        return torch.zeros((1, channels, 4, 8))

    @configclass
    class Images(ObservationGroupCfg):
        concatenate_terms: bool = False
        front: ObservationTermCfg = ObservationTermCfg(func=image, params={"channels": 3})
        rear: ObservationTermCfg = ObservationTermCfg(func=image, params={"channels": 1})
        normalized: ObservationTermCfg = ObservationTermCfg(
            func=camera_depth,
            params={"camera_cfg": SceneEntityCfg(name="depth"), "output_name": "depth_output", "max_depth": 8.0},
        )

    env = _camera_env(Images(), {"depth": SimpleNamespace(data={"depth_output": np.ones((4, 8, 1), dtype=np.float32)})})
    calls.clear()
    features = get_features_from_env(env, "video")

    assert not calls
    rgb = features["observation.images.front"]
    assert rgb["shape"] == (3, 4, 8)
    assert rgb["dtype"] == "video"
    assert "info" not in rgb
    depth = features["observation.images.rear"]
    assert depth["shape"] == (1, 4, 8)
    assert depth["dtype"] == "image"
    assert depth["info"] == {"is_depth_map": True, "depth_unit": "mm"}
    assert features["observation.images.normalized"] == depth


def _record_camera_dataset(tmp_path, image_type, raw_params):
    pytest.importorskip("agx")
    from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp import camera_depth, camera_rgb
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class CameraObservations(ObservationGroupCfg):
        concatenate_terms: bool = False
        rgb: ObservationTermCfg = ObservationTermCfg(
            func=camera_rgb, params={"camera_cfg": SceneEntityCfg(name="rgb"), "output_name": "color_output"}
        )
        range_image: ObservationTermCfg = ObservationTermCfg(
            func=camera_depth,
            params={"camera_cfg": SceneEntityCfg(name="mono"), "output_name": "depth_output", "invalid_value": 0.0},
        )
        stereo_depth: ObservationTermCfg = ObservationTermCfg(
            func=camera_depth,
            params={"camera_cfg": SceneEntityCfg(name="stereo"), "output_name": "depth_output", **raw_params},
        )

    rgb = np.full((64, 64, 3), (32, 128, 224), dtype=np.uint8)
    mono = np.tile(np.array([np.nan, 0.45678, 1.23456, 12.34567, np.inf, -np.inf, 0.0, 0.1], dtype=np.float32), (64, 8))
    stereo = np.tile(np.array([65.56789, np.inf, -np.inf, np.nan], dtype=np.float32), (64, 16))
    sensors = {
        "rgb": SimpleNamespace(data={"color_output": rgb}),
        "mono": SimpleNamespace(data={"depth_output": mono[..., None]}),
        "stereo": SimpleNamespace(data={"depth_output": stereo[..., None]}),
    }
    env = _camera_env(CameraObservations(), sensors)

    features = get_features_from_env(env, image_type)
    repo_id = "agx/metric_cameras"
    root = tmp_path / "metric_cameras"
    dataset = create_or_open_dataset(
        repo_id=repo_id,
        fps=10,
        features=features,
        output_root=root,
        use_videos=image_type == "video",
    )
    try:
        observations = prepare_obs_for_lerobot(env.observation_manager.observations, features)
        frame = build_dataset_frame(features, observations, prefix=OBS_STR)
        dataset.add_frame({**frame, "action": np.zeros(1, dtype=np.float32), "task": "dummy task"})
        dataset.save_episode()
    finally:
        dataset.finalize()
    return repo_id, root, rgb, mono, stereo


@pytest.mark.parametrize("image_type, raw_params", [("image", {}), ("video", {"invalid_value": None})])
def test_metric_camera_depth_round_trips_in_float32_millimeters(tmp_path, image_type, raw_params):
    repo_id, root, rgb, mono, stereo = _record_camera_dataset(tmp_path, image_type, raw_params)
    reopened = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")
    try:
        restored = cast(dict[str, Any], reopened[0])
        rgb_key = "observation.images.rgb"
        assert reopened.features[rgb_key]["dtype"] == image_type
        tolerance = 5 / 255 if image_type == "video" else 0
        np.testing.assert_allclose(restored[rgb_key].numpy(), rgb.transpose(2, 0, 1) / 255, atol=tolerance)

        replaced = np.where(np.isfinite(mono), mono, np.float32(0.0))
        for term, expected in (("range_image", replaced), ("stereo_depth", stereo)):
            key = f"observation.images.{term}"
            feature = reopened.features[key]
            assert feature["dtype"] == "image"
            assert feature["info"]["is_depth_map"] is True
            assert feature["info"]["depth_unit"] == "mm"
            actual = restored[key].numpy()
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual, expected[None, ...] * 1000)

        stats = reopened.meta.stats
        assert stats is not None
        np.testing.assert_allclose(stats["observation.images.range_image"]["mean"], (replaced * 1000).mean(), rtol=1e-6)
        assert np.isfinite(stats["observation.images.range_image"]["std"]).all()
    finally:
        reopened.finalize()


def test_removing_rgb_preserves_recorded_depth_statistics(tmp_path):
    from lerobot.datasets.dataset_tools import remove_feature
    from lerobot.datasets.io_utils import load_stats

    repo_id, root, *_ = _record_camera_dataset(tmp_path, "image", {})
    from agxcave.agxenvs.utils.cleanup import CleanupStack

    with CleanupStack() as cleanup:
        source = LeRobotDataset(repo_id=repo_id, root=root)
        cleanup.callback(source.finalize)
        edited = remove_feature(source, "observation.images.rgb", output_dir=tmp_path / "edited")
        cleanup.callback(edited.finalize)
        original_stats = load_stats(root)
        edited_stats = load_stats(edited.root)
        assert original_stats is not None and edited_stats is not None
        key = "observation.images.range_image"
        np.testing.assert_equal(edited_stats[key], original_stats[key])


def test_task_space_acceptance_annotation_round_trips_as_int64(tmp_path):
    features = {
        **FEATURES,
        ACTION_ACCEPTANCE_ANNOTATION: {"dtype": "int64", "shape": (1,), "names": None},
    }
    dataset = LeRobotDataset.create(
        repo_id="agx/task_space_annotation",
        fps=10,
        features=features,
        root=tmp_path / "task_space_annotation",
        use_videos=False,
    )
    dataset.add_frame(
        {
            "observation.state": np.array([0.0, 1.0], dtype=np.float32),
            "action": np.array([0.5], dtype=np.float32),
            ACTION_ACCEPTANCE_ANNOTATION: np.array([0], dtype=np.int64),
            "task": "dummy task",
        }
    )
    dataset.save_episode()
    dataset.finalize()

    reopened = LeRobotDataset(repo_id="agx/task_space_annotation", root=tmp_path / "task_space_annotation")
    frame = reopened[0]
    assert isinstance(frame, dict)
    assert int(frame[ACTION_ACCEPTANCE_ANNOTATION]) == 0
    reopened.finalize()


def test_append_rejects_action_acceptance_annotation_schema_mismatch(tmp_path):
    output_root = tmp_path / "standard"
    _create_dataset(output_root, "agx/standard", [1.0])
    annotated_features = {
        **FEATURES,
        ACTION_ACCEPTANCE_ANNOTATION: {"dtype": "int64", "shape": (1,), "names": None},
    }

    with pytest.raises(ValueError, match="different feature schema"):
        create_or_open_dataset(
            repo_id="agx/standard",
            fps=10,
            features=annotated_features,
            output_root=output_root,
            use_videos=False,
            on_exist="append",
        )


def test_append_rejects_changed_feature_definition(tmp_path):
    output_root = tmp_path / "standard"
    _create_dataset(output_root, "agx/standard", [1.0])
    mismatched_features = {
        **FEATURES,
        "action": {"dtype": "float32", "shape": (2,), "names": ["action", "extra_action"]},
    }

    with pytest.raises(ValueError, match=r"Changed feature definitions: \['action'\]"):
        create_or_open_dataset(
            repo_id="agx/standard",
            fps=10,
            features=mismatched_features,
            output_root=output_root,
            use_videos=False,
            on_exist="append",
        )


def test_parallel_append_preserves_existing_episode_indices(tmp_path):
    output_root = tmp_path / "output"
    repo_id = "agx/output"
    _create_dataset(output_root, repo_id, [10.0, 11.0])
    worker_datasets = [
        _create_dataset(tmp_path / "worker_0", "agx/worker_0", [20.0]),
        _create_dataset(tmp_path / "worker_1", "agx/worker_1", [21.0]),
    ]
    original_worker_datasets = list(worker_datasets)

    merged = merge_into_output_dataset(
        output_root=output_root,
        repo_id=repo_id,
        datasets=worker_datasets,
        on_exist="append",
    )

    assert all(actual is original for actual, original in zip(worker_datasets, original_worker_datasets, strict=True))
    assert merged.root == output_root
    assert merged.num_episodes == 4
    actions_by_episode = {}
    for index in range(len(merged)):
        frame = cast(dict[str, Any], merged[index])
        actions_by_episode[int(frame["episode_index"])] = float(frame["action"].item())
    assert actions_by_episode == {0: 10.0, 1: 11.0, 2: 20.0, 3: 21.0}
