from typing import Any, cast

import numpy as np
import pytest
from lerobot.datasets import LeRobotDataset

from agxcave.agxrl.lerobot.dataset_utils import (
    ACTION_ACCEPTANCE_ANNOTATION,
    create_or_open_dataset,
    merge_into_output_dataset,
)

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
