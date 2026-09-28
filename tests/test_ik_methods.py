from typing import Any, cast

import agx
import numpy as np
import pytest

from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for IK method tests.")

from agxcave.agxenvs.mdp.actions.ik_methods import (
    PositionIKMethod,
)
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import (
    PositionDifferentialIKMethodCfg,
    VelocityDifferentialIKMethodCfg,
    PositionIKMethodCfg,
)


def test_ik_method_config_constructs_method_with_chain():
    class FakeChain:
        pass

    chain = cast(KinematicChain, FakeChain())

    cfg = PositionIKMethodCfg()
    method = cfg.class_type(cfg, chain)

    assert isinstance(method, PositionIKMethod)
    assert method._chain is chain


def test_position_ik_method_forwards_pose_target():
    target_pose = (agx.Quat(), agx.Vec3(1.0, 2.0, 3.0))
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_IK_b(self, **kwargs):
            captured.update(kwargs)
            return [1.0, 2.0]

    result = PositionIKMethod(PositionIKMethodCfg(), cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.1, 0.2],
        target=target_pose,
    )

    assert result == [1.0, 2.0]
    assert captured == {"q_current": [0.1, 0.2], "target_pose": target_pose}


def test_position_differential_ik_method_forwards_solver_configuration():
    cfg = PositionDifferentialIKMethodCfg(solver="pseudoinverse", damping_coefficient=0.2)
    current_pose = (agx.Quat(), agx.Vec3())
    target_pose = (agx.Quat(), agx.Vec3(1.0, 2.0, 3.0))
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_FK_b(self, q):
            captured["q"] = q
            return current_pose

        def compute_jacobian(self, **kwargs):
            captured.update(kwargs)
            return np.eye(6, 2)

    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.1, 0.2],
        target=target_pose,
    )

    assert result == pytest.approx([1.1, 2.2])
    assert captured == {"q": [0.1, 0.2], "q_current": [0.1, 0.2]}


def test_velocity_differential_ik_method_forwards_target_twist():
    cfg = VelocityDifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.3)
    target_twist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_jacobian(self, **kwargs):
            captured.update(kwargs)
            return np.eye(6, 2)

    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.1, 0.2],
        target=(agx.Vec3(*target_twist[:3]), agx.Vec3(*target_twist[3:])),
    )

    assert result == pytest.approx([0.1 / 1.09, 0.2 / 1.09])
    assert captured == {"q_current": [0.1, 0.2]}


@pytest.mark.parametrize("cfg_type", [PositionDifferentialIKMethodCfg, VelocityDifferentialIKMethodCfg])
def test_differential_ik_config_rejects_negative_damping(cfg_type):
    with pytest.raises(ValueError, match="damping_coefficient must be non-negative"):
        cfg_type(damping_coefficient=-0.1)
