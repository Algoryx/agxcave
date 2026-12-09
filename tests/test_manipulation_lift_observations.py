import math
from types import SimpleNamespace
from typing import cast

import agx
import pytest
import torch
from scipy.spatial.transform import Rotation

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxtasks.manipulation.lift import mdp
from agxcave.agxtasks.manipulation.lift.mdp import observations as lift_observations


@pytest.mark.parametrize(
    ("root_rotvec", "tcp_rotvec", "object_rotvec"),
    [
        pytest.param((0, 0, 0), (0, 0, 0), (0, 0, 0), id="identity"),
        pytest.param((0.7, 0, 0), (0, -0.4, 0), (0, 0, math.pi / 2), id="distinct-axes"),
        pytest.param((0.7, 0, 0), (0.7, 0, 0), (0, 0, math.pi / 2), id="coincident-frames"),
        pytest.param((0.3, -0.5, 0.2), (-0.4, 0.1, 0.6), (0, math.pi - 1e-7, 0), id="mixed-axes-near-pi"),
    ],
)
@pytest.mark.parametrize("custom_names", [False, True])
@pytest.mark.parametrize("quaternion_sign", [1, -1])
def test_object_rotation_representations(root_rotvec, tcp_rotvec, object_rotvec, custom_names, quaternion_sign):
    # Define a single world-space scene independently of AGX quaternion composition.
    root_rotation = Rotation.from_rotvec(root_rotvec)
    tcp_rotation = Rotation.from_rotvec(tcp_rotvec)
    object_rotation = Rotation.from_rotvec(object_rotvec)
    root = agx.RigidBody()
    root.setRotation(agx.Quat(*root_rotation.as_quat()))
    root.setPosition(agx.Vec3(2, 1, -3))
    tcp = agx.ObserverFrame("tool")
    tcp.setRotation(agx.Quat(*tcp_rotation.as_quat()))
    tcp.setPosition(agx.Vec3(3, -2, 1))
    body = agx.RigidBody()
    body.setRotation(agx.Quat(*(quaternion_sign * object_rotation.as_quat())))
    body.setPosition(agx.Vec3(-1, 4, 2))
    robot_name, object_name = ("arm", "part") if custom_names else ("robot", "cube")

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
        SimpleNamespace(
            scene=SimpleNamespace(
                articulations={robot_name: robot}, rigid_bodies={object_name: SimpleNamespace(body=body)}
            ),
            device=torch.device("cpu"),
        ),
    )
    params = (
        {"robot_cfg": SceneEntityCfg(robot_name), "object_cfg": SceneEntityCfg(object_name)} if custom_names else {}
    )
    for quat_observation, rotation_6d_observation, reference_rotation in [
        (mdp.object_rotation_in_robot_root_frame, mdp.object_rotation_6d_in_robot_root_frame, root_rotation),
        (mdp.object_rotation_in_end_effector_frame, mdp.object_rotation_6d_in_end_effector_frame, tcp_rotation),
    ]:
        # Column-vector coordinates: express each object axis in the reference frame.
        expected_matrix = reference_rotation.as_matrix().T @ object_rotation.as_matrix()
        expected_quat = torch.tensor(Rotation.from_matrix(expected_matrix).as_quat(), dtype=torch.float32).unsqueeze(0)
        expected_6d = torch.tensor(expected_matrix[:, :2].T.flatten(), dtype=torch.float32).unsqueeze(0)
        quat = quat_observation(env, **params)
        rotation_6d = rotation_6d_observation(env, **params)
        assert quat.shape == (1, 4)
        assert rotation_6d.shape == (1, 6)
        assert quat.dtype == rotation_6d.dtype == torch.float32
        assert quat.device == rotation_6d.device == env.device
        # q and -q represent the same orientation; neither sign is part of the API contract.
        if torch.sum(quat * expected_quat).item() < 0:
            expected_quat = -expected_quat
        torch.testing.assert_close(quat, expected_quat, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(rotation_6d, expected_6d, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("task_observation", "module_observation"),
    [
        (
            mdp.object_position_in_robot_root_frame,
            lift_observations.object_position_in_robot_root_frame,
        ),
        (
            mdp.object_position_in_end_effector_frame,
            lift_observations.object_position_in_end_effector_frame,
        ),
        (
            mdp.object_rotation_in_robot_root_frame,
            lift_observations.object_rotation_in_robot_root_frame,
        ),
        (
            mdp.object_rotation_6d_in_robot_root_frame,
            lift_observations.object_rotation_6d_in_robot_root_frame,
        ),
        (
            mdp.object_rotation_in_end_effector_frame,
            lift_observations.object_rotation_in_end_effector_frame,
        ),
        (
            mdp.object_rotation_6d_in_end_effector_frame,
            lift_observations.object_rotation_6d_in_end_effector_frame,
        ),
    ],
)
def test_object_observations_preserve_lift_imports(task_observation, module_observation):
    assert task_observation is module_observation
