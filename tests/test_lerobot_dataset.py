import numpy as np

from lerobot.datasets import LeRobotDataset


def test_create_finalize_and_reopen_dummy_lerobot_dataset(tmp_path):
    features = {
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

    dataset = LeRobotDataset.create(
        repo_id="agx/dummy",
        fps=10,
        features=features,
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
