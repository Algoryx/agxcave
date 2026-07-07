import torch

from agxcave.agxrl.lerobot.async_inference import prepare_raw_observation


def test_prepare_raw_observation_preserves_grouped_vector_features():
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["joint_0", "joint_1"],
        },
        "observation.environment_state": {
            "dtype": "float32",
            "shape": (3,),
            "names": ["object_0", "object_1", "target_0"],
        },
        "action": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["action_0"],
        },
    }
    robot_obs = {
        "joint_0": 1.0,
        "joint_1": 2.0,
        "object_0": 3.0,
        "object_1": 4.0,
        "target_0": 5.0,
        "action_0": 99.0,
        "task": "lift cube",
    }

    observation = prepare_raw_observation(robot_obs, features, policy_image_features={})

    assert set(observation) == {"observation.state", "observation.environment_state", "task"}
    torch.testing.assert_close(observation["observation.state"], torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(
        observation["observation.environment_state"],
        torch.tensor([[3.0, 4.0, 5.0]]),
    )
    assert observation["task"] == "lift cube"
