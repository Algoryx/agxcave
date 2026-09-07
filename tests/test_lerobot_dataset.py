from typing import Any, cast

import numpy as np
from lerobot.datasets import LeRobotDataset

from agxcave.agxrl.lerobot.dataset_utils import merge_into_output_dataset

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
