from typing import Any, cast

import agx
import numpy as np
import pytest

from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for IK method tests.")

from agxcave.agxenvs.mdp.actions.ik_methods import (
    HybridTarget,
    PositionIKMethod,
)
from agxcave.agxenvs.mdp.actions import ik_methods
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import (
    HybridPositionIKMethodCfg,
    HybridVelocityIKMethodCfg,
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


@pytest.mark.parametrize(
    ("task_space_components", "message"),
    [
        ((), "at least one component"),
        (("linear", "linear"), "must not contain duplicate"),
    ],
)
def test_differential_ik_config_rejects_invalid_task_space_components(task_space_components, message):
    with pytest.raises(ValueError, match=message):
        VelocityDifferentialIKMethodCfg(task_space_components=task_space_components)


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
@pytest.mark.parametrize("task_space_components", [("linear", "angular"), ("linear",)])
@pytest.mark.parametrize("rotation_angle", [0.0, 0.4])
def test_position_differential_ik_translation_and_rotation(solver, task_space_components, rotation_angle):
    # Each joint contributes 2 to translation and 3 to rotation. This has a
    # closed-form solution that distinguishes the three-row and six-row solves.
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3(1.0, 2.0, 3.0)

        def compute_jacobian(self, *, q_current):
            return np.vstack((2.0 * np.eye(3), 3.0 * np.eye(3)))

    cfg = PositionDifferentialIKMethodCfg(
        solver=solver,
        damping_coefficient=0.3,
        task_space_components=task_space_components,
    )
    q_current = (0.1, 0.2, -0.3)
    q = np.array(q_current)
    translation = np.array([0.1, -0.2, 0.3])
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=q_current,
        target=(agx.Quat(rotation_angle, agx.Vec3(0, 0, 1)), agx.Vec3(*(translation + [1.0, 2.0, 3.0]))),
    )

    damping_squared = 0.3**2 if solver == "damped_least_squares" else 0.0
    numerator = 2.0 * translation
    denominator = 4.0 + damping_squared
    if "angular" in task_space_components:
        numerator += 3.0 * np.array([0.0, 0.0, rotation_angle])
        denominator += 9.0
    assert result == pytest.approx(q + numerator / denominator)


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
@pytest.mark.parametrize("task_space_components", [("linear", "angular"), ("linear",)])
@pytest.mark.parametrize("angular_velocity", [(0.0, 0.0, 0.0), (0.4, -0.5, 0.6)])
def test_velocity_differential_ik_translation_and_rotation(solver, task_space_components, angular_velocity):
    class FakeChain:
        def compute_jacobian(self, *, q_current):
            return np.vstack((2.0 * np.eye(3), 3.0 * np.eye(3)))

    cfg = VelocityDifferentialIKMethodCfg(
        solver=solver,
        damping_coefficient=0.3,
        task_space_components=task_space_components,
    )
    linear_velocity = np.array([0.1, -0.2, 0.3])
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.1, 0.2, -0.3],
        target=(agx.Vec3(*linear_velocity), agx.Vec3(*angular_velocity)),
    )

    damping_squared = 0.3**2 if solver == "damped_least_squares" else 0.0
    numerator = 2.0 * linear_velocity
    denominator = 4.0 + damping_squared
    if "angular" in task_space_components:
        numerator += 3.0 * np.array(angular_velocity)
        denominator += 9.0
    assert result == pytest.approx(numerator / denominator)


def test_hybrid_velocity_ik_uses_configured_task_space_components_before_removing_fixed_joints():
    class FakeChain:
        def compute_jacobian(self, *, q_current):
            return np.vstack(
                (np.zeros((3, 4)), np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
            )

    cfg = HybridVelocityIKMethodCfg(solver="pseudoinverse", task_space_components=("angular",))
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.0, 0.0, 0.0, 0.0],
        target=HybridTarget(
            fixed_joint_targets={0: 0.2},
            remaining_task_target=(agx.Vec3(), agx.Vec3(0.4, -0.5, 0.6)),
        ),
    )

    assert result == pytest.approx([0.2, 0.4, -0.5, 0.6])


def test_hybrid_position_ik_evaluates_the_direct_joint_targets_before_solving_the_remainder():
    captured: dict[str, np.ndarray] = {}

    class FakeChain:
        def compute_FK_b(self, q):
            captured["fk_q"] = np.asarray(q)
            return agx.Quat(), agx.Vec3(q[1], q[2], q[3])

        def compute_jacobian(self, *, q_current):
            captured["jacobian_q"] = np.asarray(q_current)
            return np.vstack(
                (np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]), np.zeros((3, 4)))
            )

    cfg = HybridPositionIKMethodCfg(solver="pseudoinverse", task_space_components=("linear",))
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.0, 0.0, 0.0, 0.0],
        target=HybridTarget(
            fixed_joint_targets={0: 0.2},
            remaining_task_target=(agx.Quat(), agx.Vec3(0.4, -0.5, 0.6)),
        ),
    )

    assert result == pytest.approx([0.2, 0.4, -0.5, 0.6])
    assert captured["fk_q"] == pytest.approx([0.2, 0.0, 0.0, 0.0])
    assert captured["jacobian_q"] == pytest.approx([0.2, 0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "components, expected",
    [
        (("linear",), [0.2, 0.4, -0.5, 0.6]),
        (("angular",), [0.2, 0.8, 0.0, 0.0]),
        (("linear", "angular"), [0.2, 0.6, -0.5, 0.6]),
    ],
)
@pytest.mark.parametrize("cfg_type", [PositionDifferentialIKMethodCfg, HybridPositionIKMethodCfg])
def test_hybrid_position_ik_computes_orientation_error_only_when_requested(monkeypatch, components, expected, cfg_type):
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3()

        def compute_jacobian(self, *, q_current):
            jacobian = np.zeros((6, 4))
            jacobian[:3, 1:] = np.eye(3)
            jacobian[5, 1] = 1.0
            return jacobian

    orientation_calls = []
    original_error = ik_methods.angle_axis_error

    def capture_error(*args):
        orientation_calls.append(True)
        return original_error(*args)

    monkeypatch.setattr(ik_methods, "angle_axis_error", capture_error)
    cfg = cfg_type(solver="pseudoinverse", task_space_components=components)
    pose = (agx.Quat(0.8, agx.Vec3.Z_AXIS()), agx.Vec3(0.4, -0.5, 0.6))
    target = (
        HybridTarget(fixed_joint_targets={0: 0.2}, remaining_task_target=pose)
        if cfg_type is HybridPositionIKMethodCfg
        else pose
    )
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain())).compute_joint_targets(
        q_current=[0.2, 0.0, 0.0, 0.0],
        target=target,
    )
    assert result == pytest.approx(expected)
    assert orientation_calls == ([True] if "angular" in components else [])
