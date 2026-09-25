from typing import Any, cast

import agx
import pytest

from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for IK method tests.")

from agxcave.agxenvs.mdp.actions.ik_methods import (
    PositionDifferentialIKMethod,
    PositionIKMethod,
    VelocityDifferentialIKMethod,
)
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import DifferentialIKMethodCfg, PositionIKMethodCfg


def test_position_ik_method_forwards_pose_target():
    target_pose = (agx.Quat(), agx.Vec3(1.0, 2.0, 3.0))
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_joint_position_targets_ik_b(self, **kwargs):
            captured.update(kwargs)
            return [1.0, 2.0]

    result = PositionIKMethod(PositionIKMethodCfg()).compute_joint_targets(
        cast(KinematicChain, FakeChain()),
        q_current=[0.1, 0.2],
        current_pose=(agx.Quat(), agx.Vec3()),
        target=target_pose,
    )

    assert result == [1.0, 2.0]
    assert captured == {"q_current": [0.1, 0.2], "target_pose": target_pose}


def test_position_differential_ik_method_forwards_solver_configuration():
    cfg = DifferentialIKMethodCfg(solver="pseudoinverse", damping_coefficient=0.2)
    current_pose = (agx.Quat(), agx.Vec3())
    target_pose = (agx.Quat(), agx.Vec3(1.0, 2.0, 3.0))
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_joint_position_targets_differential_ik_b(self, **kwargs):
            captured.update(kwargs)
            return [1.0, 2.0]

    result = PositionDifferentialIKMethod(cfg).compute_joint_targets(
        cast(KinematicChain, FakeChain()),
        q_current=[0.1, 0.2],
        current_pose=current_pose,
        target=target_pose,
    )

    assert result == [1.0, 2.0]
    assert captured == {
        "q_current": [0.1, 0.2],
        "current_pose": current_pose,
        "target_pose": target_pose,
        "solver": "pseudoinverse",
        "damping_coefficient": 0.2,
    }


def test_velocity_differential_ik_method_forwards_target_twist():
    cfg = DifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.3)
    target_twist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_joint_velocity_targets_differential_ik_b(self, **kwargs):
            captured.update(kwargs)
            return [1.0, 2.0]

    result = VelocityDifferentialIKMethod(cfg).compute_joint_targets(
        cast(KinematicChain, FakeChain()),
        q_current=[0.1, 0.2],
        current_pose=(agx.Quat(), agx.Vec3()),
        target=target_twist,
    )

    assert result == [1.0, 2.0]
    assert captured == {
        "q_current": [0.1, 0.2],
        "target_twist": target_twist,
        "solver": "damped_least_squares",
        "damping_coefficient": 0.3,
    }
