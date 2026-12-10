import math
from types import SimpleNamespace
from typing import cast

import agx
import pytest
import torch
from scipy.spatial.transform import Rotation

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp import (
    end_effector_pose_6d_in_robot_root_frame,
    end_effector_pose_quat_in_robot_root_frame,
)


@pytest.mark.parametrize(
    ("root_rotvec", "tcp_rotvec"),
    [
        pytest.param((0, 0, 0), (0, 0, 0), id="identity"),
        pytest.param((0.7, 0, 0), (0, -0.4, 0), id="distinct-axes"),
        pytest.param((0.3, -0.5, 0.2), (0.3, -0.5, 0.2), id="same-orientation"),
        pytest.param((0.3, -0.5, 0.2), (0, math.pi - 1e-7, 0), id="near-pi"),
    ],
)
@pytest.mark.parametrize("custom_name", [False, True])
def test_end_effector_pose_representations(root_rotvec, tcp_rotvec, custom_name):
    root_rotation = Rotation.from_rotvec(root_rotvec)
    tcp_rotation = Rotation.from_rotvec(tcp_rotvec)
    root_position = torch.tensor([2.0, 1.0, -3.0])
    tcp_position = torch.tensor([3.0, -2.0, 1.0])
    root = agx.RigidBody()
    root.setRotation(agx.Quat(*root_rotation.as_quat()))
    root.setPosition(agx.Vec3(*root_position.tolist()))
    tcp = agx.ObserverFrame("tool")
    tcp.setRotation(agx.Quat(*tcp_rotation.as_quat()))
    tcp.setPosition(agx.Vec3(*tcp_position.tolist()))
    robot_name = "arm" if custom_name else "robot"

    def get_observer_frame(name):
        assert name == "tool"
        return tcp

    robot = SimpleNamespace(
        ref_body=root,
        cfg=SimpleNamespace(ee_frame_name="tool"),
        get_observer_frame=get_observer_frame,
    )
    env = cast(
        ManagerBasedEnv,
        SimpleNamespace(scene=SimpleNamespace(articulations={robot_name: robot}), device=torch.device("cpu")),
    )
    params = {"robot_cfg": SceneEntityCfg(robot_name)} if custom_name else {}
    quat_pose = end_effector_pose_quat_in_robot_root_frame(env, **params)
    pose_6d = end_effector_pose_6d_in_robot_root_frame(env, **params)

    # Compute expected poses independently of AGX transform composition.
    expected_rotation = root_rotation.as_matrix().T @ tcp_rotation.as_matrix()
    expected_position = torch.tensor(
        root_rotation.as_matrix().T @ (tcp_position - root_position).numpy(), dtype=torch.float32
    ).unsqueeze(0)
    expected_quat = torch.tensor(Rotation.from_matrix(expected_rotation).as_quat(), dtype=torch.float32).unsqueeze(0)
    expected_6d = torch.tensor(expected_rotation[:, :2].T.flatten(), dtype=torch.float32).unsqueeze(0)
    assert quat_pose.shape == (1, 7)
    assert pose_6d.shape == (1, 9)
    assert quat_pose.dtype == pose_6d.dtype == torch.float32
    assert quat_pose.device == pose_6d.device == env.device
    torch.testing.assert_close(quat_pose[:, :3], expected_position, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pose_6d[:, :3], expected_position, atol=1e-6, rtol=1e-6)
    if torch.sum(quat_pose[:, 3:] * expected_quat).item() < 0:
        expected_quat = -expected_quat
    torch.testing.assert_close(quat_pose[:, 3:], expected_quat, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pose_6d[:, 3:], expected_6d, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "observation", [end_effector_pose_quat_in_robot_root_frame, end_effector_pose_6d_in_robot_root_frame]
)
def test_end_effector_pose_requires_configured_frame(observation):
    robot = SimpleNamespace(cfg=SimpleNamespace(ee_frame_name=None))
    env = cast(ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(articulations={"robot": robot})))
    with pytest.raises(ValueError, match="must configure ee_frame_name"):
        observation(env)
