from typing import Any, cast

import agx
import numpy as np
import pytest

from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for IK method tests.")

from agxcave.agxenvs.mdp.actions.boom_tip_actions import BoomTipPositionTarget, BoomTipVelocityTarget
from agxcave.agxenvs.mdp.actions.ik_methods import (
    BoomTipIKMethod,
    DifferentialIKMethod,
    PositionIKMethod,
)
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import (
    BaseIKMethodCfg,
    BoomTipIKMethodCfg,
    DifferentialIKMethodCfg,
    PositionIKMethodCfg,
)
from agxcave.agxenvs.mdp.actions.ik_objectives import (
    BOOM_TIP_POSITION,
    BOOM_TIP_VELOCITY,
    LINEAR_VELOCITY,
    POSE,
    POSITION,
    TWIST,
    IKObjectiveType,
)


@pytest.mark.parametrize(
    ("cfg_type", "method_type"),
    [
        (PositionIKMethodCfg, PositionIKMethod),
        (DifferentialIKMethodCfg, DifferentialIKMethod),
        (BoomTipIKMethodCfg, BoomTipIKMethod),
    ],
)
def test_ik_method_config_constructs_method_with_chain(cfg_type, method_type):
    class FakeChain:
        pass

    chain = cast(KinematicChain, FakeChain())

    cfg = cfg_type()
    assert isinstance(cfg, BaseIKMethodCfg)
    cfg.validate()
    method = cfg.class_type(cfg, chain, objective=BOOM_TIP_POSITION if cfg_type is BoomTipIKMethodCfg else POSE)

    assert isinstance(method, method_type)
    assert method.cfg is cfg
    assert method._chain is chain


def test_position_ik_method_forwards_pose_target():
    target_pose = (agx.Quat(), agx.Vec3(1.0, 2.0, 3.0))
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_IK_b(self, **kwargs):
            captured.update(kwargs)
            return [1.0, 2.0]

    result = PositionIKMethod(
        PositionIKMethodCfg(), cast(KinematicChain, FakeChain()), objective=POSE
    ).compute_joint_targets(
        q_current=[0.1, 0.2],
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
        def compute_FK_b(self, q):
            captured["q"] = q
            return current_pose

        def compute_jacobian(self, **kwargs):
            captured.update(kwargs)
            return np.eye(6, 2)

    result = DifferentialIKMethod(cfg, cast(KinematicChain, FakeChain()), objective=POSE).compute_joint_targets(
        q_current=[0.1, 0.2],
        target=target_pose,
    )

    assert result == pytest.approx([1.1, 2.2])
    assert captured == {"q": [0.1, 0.2], "q_current": [0.1, 0.2]}


def test_velocity_differential_ik_method_forwards_target_twist():
    cfg = DifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.3)
    target_twist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    captured: dict[str, Any] = {}

    class FakeChain:
        def compute_jacobian(self, **kwargs):
            captured.update(kwargs)
            return np.eye(6, 2)

    result = DifferentialIKMethod(cfg, cast(KinematicChain, FakeChain()), objective=TWIST).compute_joint_targets(
        q_current=[0.1, 0.2],
        target=(agx.Vec3(*target_twist[:3]), agx.Vec3(*target_twist[3:])),
    )

    assert result == pytest.approx([0.1 / 1.09, 0.2 / 1.09])
    assert captured == {"q_current": [0.1, 0.2]}


@pytest.mark.parametrize(
    "cfg_type",
    [
        DifferentialIKMethodCfg,
        BoomTipIKMethodCfg,
    ],
)
def test_differential_ik_config_rejects_negative_damping(cfg_type):
    with pytest.raises(ValueError, match="damping_coefficient must be non-negative"):
        cfg_type(damping_coefficient=-0.1)


@pytest.mark.parametrize(
    "cfg_type",
    [
        DifferentialIKMethodCfg,
        BoomTipIKMethodCfg,
    ],
)
def test_differential_ik_config_rejects_task_space_components(cfg_type):
    with pytest.raises(TypeError, match="task_space_components"):
        cfg_type(task_space_components=("linear",))


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
@pytest.mark.parametrize("rotation_angle", [0.0, 0.4])
@pytest.mark.parametrize("constrain_orientation", [False, True])
def test_position_differential_ik_translation_and_rotation(solver, rotation_angle, constrain_orientation):
    # Each joint contributes 2 to translation and 3 to rotation. This has a
    # closed-form solution that distinguishes the three-row and six-row solves.
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3(1.0, 2.0, 3.0)

        def compute_jacobian(self, *, q_current):
            return np.vstack((2.0 * np.eye(3), 3.0 * np.eye(3)))

    q_current = (0.1, 0.2, -0.3)
    q = np.array(q_current)
    translation = np.array([0.1, -0.2, 0.3])
    position = agx.Vec3(*(translation + [1.0, 2.0, 3.0]))
    chain = cast(KinematicChain, FakeChain())
    if constrain_orientation:
        cfg = DifferentialIKMethodCfg(solver=solver, damping_coefficient=0.3)
        result = DifferentialIKMethod(cfg, chain, objective=POSE).compute_joint_targets(
            q_current=q_current, target=(agx.Quat(rotation_angle, agx.Vec3.Z_AXIS()), position)
        )
    else:
        position_cfg = DifferentialIKMethodCfg(solver=solver, damping_coefficient=0.3)
        result = DifferentialIKMethod(position_cfg, chain, objective=POSITION).compute_joint_targets(
            q_current=q_current, target=(agx.Quat(), position)
        )

    damping_squared = 0.3**2 if solver == "damped_least_squares" else 0.0
    numerator = 2.0 * translation
    denominator = 4.0 + damping_squared
    if constrain_orientation:
        numerator += 3.0 * np.array([0.0, 0.0, rotation_angle])
        denominator += 9.0
    assert result == pytest.approx(q + numerator / denominator)


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
@pytest.mark.parametrize("translation_only", [False, True])
@pytest.mark.parametrize("angular_velocity", [(0.0, 0.0, 0.0), (0.4, -0.5, 0.6)])
def test_velocity_differential_ik_translation_and_rotation(solver, translation_only, angular_velocity):
    class FakeChain:
        def compute_jacobian(self, *, q_current):
            return np.vstack((2.0 * np.eye(3), 3.0 * np.eye(3)))

    linear_velocity = np.array([0.1, -0.2, 0.3])
    chain = cast(KinematicChain, FakeChain())
    if translation_only:
        cfg = DifferentialIKMethodCfg(solver=solver, damping_coefficient=0.3)
        result = DifferentialIKMethod(cfg, chain, objective=LINEAR_VELOCITY).compute_joint_targets(
            q_current=[0.1, 0.2, -0.3], target=(agx.Vec3(*linear_velocity), agx.Vec3())
        )
    else:
        twist_cfg = DifferentialIKMethodCfg(solver=solver, damping_coefficient=0.3)
        result = DifferentialIKMethod(twist_cfg, chain, objective=TWIST).compute_joint_targets(
            q_current=[0.1, 0.2, -0.3], target=(agx.Vec3(*linear_velocity), agx.Vec3(*angular_velocity))
        )

    damping_squared = 0.3**2 if solver == "damped_least_squares" else 0.0
    numerator = 2.0 * linear_velocity
    denominator = 4.0 + damping_squared
    if not translation_only:
        numerator += 3.0 * np.array(angular_velocity)
        denominator += 9.0
    assert result == pytest.approx(numerator / denominator)


def test_boom_tip_velocity_ik_solves_translation_and_preserves_slew_velocity():
    class FakeChain:
        def compute_jacobian(self, *, q_current):
            return np.vstack(
                (np.array([[2.0, 1.0, 0.0, 0.0], [3.0, 0.0, 1.0, 0.0], [4.0, 0.0, 0.0, 1.0]]), np.ones((3, 4)))
            )

    cfg = BoomTipIKMethodCfg(solver="pseudoinverse")
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain()), objective=BOOM_TIP_VELOCITY).compute_joint_targets(
        q_current=[0.0, 0.0, 0.0, 0.0],
        target=BoomTipVelocityTarget(slew_joint_index=0, slew_velocity=0.2, linear_velocity_b=agx.Vec3(0.4, -0.5, 0.6)),
    )

    assert result == pytest.approx([0.2, 0.4, -0.5, 0.6])


def test_boom_tip_position_ik_evaluates_the_prescribed_slew_before_solving_translation():
    captured: dict[str, np.ndarray] = {}

    class FakeChain:
        def compute_FK_b(self, q):
            captured["fk_q"] = np.asarray(q)
            return agx.Quat(), agx.Vec3(q[1], q[2], q[3])

        def compute_jacobian(self, *, q_current):
            captured["jacobian_q"] = np.asarray(q_current)
            return np.vstack(
                (np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]), np.ones((3, 4)))
            )

    cfg = BoomTipIKMethodCfg(solver="pseudoinverse")
    result = cfg.class_type(cfg, cast(KinematicChain, FakeChain()), objective=BOOM_TIP_POSITION).compute_joint_targets(
        q_current=[0.0, 0.0, 0.0, 0.0],
        target=BoomTipPositionTarget(slew_joint_index=0, slew_position=0.2, position_b=agx.Vec3(0.4, -0.5, 0.6)),
    )

    assert result == pytest.approx([0.2, 0.4, -0.5, 0.6])
    assert captured["fk_q"] == pytest.approx([0.2, 0.0, 0.0, 0.0])
    assert captured["jacobian_q"] == pytest.approx([0.2, 0.0, 0.0, 0.0])


def test_shared_solver_keeps_each_explicit_objective_independent():
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3()

        def compute_jacobian(self, *, q_current):
            return np.vstack((2.0 * np.eye(3), 3.0 * np.eye(3)))

    def solver(objective):
        return DifferentialIKMethod(
            DifferentialIKMethodCfg(solver="pseudoinverse"), cast(KinematicChain, FakeChain()), objective=objective
        )

    q = [0.1, 0.2, 0.3]
    target = agx.Vec3(0.2, -0.4, 0.6)
    # Zero angular velocity and unconstrained angular velocity are distinct
    # objectives, even when using the same numerical solver configuration.
    assert solver(TWIST).compute_joint_targets(q_current=q, target=(target, agx.Vec3())) == pytest.approx(
        [0.4 / 13, -0.8 / 13, 1.2 / 13]
    )
    assert solver(LINEAR_VELOCITY).compute_joint_targets(q_current=q, target=(target, agx.Vec3())) == pytest.approx(
        [0.1, -0.2, 0.3]
    )
    assert solver(POSE).compute_joint_targets(q_current=q, target=(agx.Quat(), target)) == pytest.approx(
        np.array(q) + [0.4 / 13, -0.8 / 13, 1.2 / 13]
    )
    assert solver(POSITION).compute_joint_targets(q_current=q, target=(agx.Quat(), target)) == pytest.approx(
        [0.2, 0.0, 0.6]
    )


def test_explicit_solves_return_none_when_jacobian_is_unavailable():
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3()

        def compute_jacobian(self, *, q_current):
            return None

    def solver(objective):
        return DifferentialIKMethod(DifferentialIKMethodCfg(), cast(KinematicChain, FakeChain()), objective=objective)

    q = [0.0] * 3
    vector = agx.Vec3(0.1, 0.2, 0.3)
    assert solver(POSITION).compute_joint_targets(q_current=q, target=(agx.Quat(), vector)) is None
    assert solver(POSE).compute_joint_targets(q_current=q, target=(agx.Quat(), vector)) is None
    assert solver(LINEAR_VELOCITY).compute_joint_targets(q_current=q, target=(vector, agx.Vec3())) is None
    assert solver(TWIST).compute_joint_targets(q_current=q, target=(vector, agx.Vec3())) is None


@pytest.mark.parametrize("solver_name", ["pseudoinverse", "damped_least_squares"])
@pytest.mark.parametrize("slew_index", [0, 2])
def test_boom_tip_solver_supports_both_objectives_with_the_same_configuration(solver_name, slew_index):
    remaining = [index for index in range(4) if index != slew_index]
    jacobian_calls = []

    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3(*(q[index] for index in remaining))

        def compute_jacobian(self, *, q_current):
            jacobian_calls.append(list(q_current))
            jacobian = np.ones((6, 4))
            jacobian[:3, remaining] = np.eye(3)
            return jacobian

    cfg = BoomTipIKMethodCfg(solver=solver_name, damping_coefficient=0.3)

    def solver(objective):
        return cfg.class_type(cfg, cast(KinematicChain, FakeChain()), objective=objective)

    q = [0.1, 0.2, 0.3, 0.4]
    delta = np.array([0.4, -0.5, 0.6])
    position = np.array(q)[remaining] + delta
    denominator = 1.09 if solver_name == "damped_least_squares" else 1.0
    expected_positions = np.array(q)
    expected_positions[slew_index] = 0.7
    expected_positions[remaining] += delta / denominator
    assert solver(BOOM_TIP_POSITION).compute_joint_targets(
        q_current=q,
        target=BoomTipPositionTarget(slew_index, 0.7, agx.Vec3(*position)),
    ) == pytest.approx(expected_positions)
    expected_jacobian_q = list(q)
    expected_jacobian_q[slew_index] = 0.7
    assert jacobian_calls[-1] == pytest.approx(expected_jacobian_q)

    expected_velocities = np.zeros(4)
    expected_velocities[slew_index] = -0.2
    expected_velocities[remaining] = delta / denominator
    assert solver(BOOM_TIP_VELOCITY).compute_joint_targets(
        q_current=q,
        target=BoomTipVelocityTarget(slew_index, -0.2, agx.Vec3(*delta)),
    ) == pytest.approx(expected_velocities)
    assert jacobian_calls[-1] == pytest.approx(q)
    assert q == [0.1, 0.2, 0.3, 0.4]


def test_boom_tip_solver_preserves_slew_commands_without_a_translation_solve():
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3()

        def compute_jacobian(self, *, q_current):
            raise AssertionError("Zero translation must not require a Jacobian solve.")

    cfg = BoomTipIKMethodCfg()

    def solver(objective):
        return cfg.class_type(cfg, cast(KinematicChain, FakeChain()), objective=objective)

    assert solver(BOOM_TIP_POSITION).compute_joint_targets(
        q_current=[0.1, 0.2, 0.3], target=BoomTipPositionTarget(1, 0.7, agx.Vec3())
    ) == pytest.approx([0.1, 0.7, 0.3])
    assert solver(BOOM_TIP_VELOCITY).compute_joint_targets(
        q_current=[0.1, 0.2, 0.3], target=BoomTipVelocityTarget(1, -0.4, agx.Vec3())
    ) == pytest.approx([0.0, -0.4, 0.0])


def test_boom_tip_solver_returns_none_when_translation_jacobian_is_unavailable():
    class FakeChain:
        def compute_FK_b(self, q):
            return agx.Quat(), agx.Vec3()

        def compute_jacobian(self, *, q_current):
            return None

    cfg = BoomTipIKMethodCfg()

    def solver(objective):
        return cfg.class_type(cfg, cast(KinematicChain, FakeChain()), objective=objective)

    assert (
        solver(BOOM_TIP_POSITION).compute_joint_targets(
            q_current=[0.1, 0.2, 0.3], target=BoomTipPositionTarget(1, 0.7, agx.Vec3(1, 0, 0))
        )
        is None
    )
    assert (
        solver(BOOM_TIP_VELOCITY).compute_joint_targets(
            q_current=[0.1, 0.2, 0.3], target=BoomTipVelocityTarget(1, -0.4, agx.Vec3(1, 0, 0))
        )
        is None
    )


@pytest.mark.parametrize(
    "cfg_type,objective",
    [
        (PositionIKMethodCfg, POSITION),
        (PositionIKMethodCfg, TWIST),
        (DifferentialIKMethodCfg, BOOM_TIP_POSITION),
        (BoomTipIKMethodCfg, POSE),
    ],
)
def test_ik_method_validates_objective_in_config_and_construction(cfg_type, objective):
    cfg = cfg_type()
    with pytest.raises(ValueError, match=f"does not support IK objective {objective.type.name!r}"):
        cfg.validate_objective(objective)
    with pytest.raises(ValueError, match=f"does not support IK objective {objective.type.name!r}"):
        cfg.class_type(cfg, cast(KinematicChain, None), objective)


def test_differential_ik_accepts_a_new_typed_objective_without_a_new_constructor():
    from agxcave.agxenvs.mdp.actions.ik_objectives import DifferentialIKProblem, IKObjective

    class Chain(KinematicChain):
        def __init__(self):
            self.calls = []

        def compute_jacobian(self, q_current):
            self.calls.append(list(q_current))
            return np.eye(6, 3)

    def build_problem(chain: KinematicChain, q, distance: float) -> DifferentialIKProblem:
        return DifferentialIKProblem(q, np.array([distance]), np.array(q, dtype=float), np.array([0]))

    objective = IKObjective(IKObjectiveType.POSITION, build_problem, slice(1))

    class CustomMethod(DifferentialIKMethod[float]):
        SUPPORTED_OBJECTIVES = frozenset({IKObjectiveType.POSITION})

    cfg = DifferentialIKMethodCfg[float](class_type=CustomMethod, solver="pseudoinverse")
    cfg.validate_objective(objective)
    chain = Chain()
    solver = cfg.class_type(cfg, chain, objective)
    q = [1, 2, 3]
    assert solver.compute_joint_targets(q_current=q, target=0.5) == pytest.approx([1.5, 2, 3])
    assert solver.compute_joint_targets(q_current=q, target=-0.5) == pytest.approx([0.5, 2, 3])
    assert q == [1, 2, 3]
    assert chain.calls == [q, q]


@pytest.mark.parametrize(
    "cfg_name,extra",
    [
        ("TaskSpacePositionActionCfg", {}),
        ("TaskSpacePoseActionCfg", {}),
        ("TaskSpaceLinearVelocityActionCfg", {}),
        ("TaskSpaceTwistActionCfg", {}),
        ("BoomTipPositionActionCfg", {"slew_joint_name": "slew_hinge_joint"}),
        ("BoomTipVelocityActionCfg", {"slew_joint_name": "slew_hinge_joint"}),
    ],
)
def test_action_config_round_trip_keeps_objectives_out_of_serialized_settings(cfg_name, extra):
    from agxcave.agxenvs.mdp.actions import actions_cfg

    configs = {
        "TaskSpacePositionActionCfg": actions_cfg.TaskSpacePositionActionCfg,
        "TaskSpacePoseActionCfg": actions_cfg.TaskSpacePoseActionCfg,
        "TaskSpaceLinearVelocityActionCfg": actions_cfg.TaskSpaceLinearVelocityActionCfg,
        "TaskSpaceTwistActionCfg": actions_cfg.TaskSpaceTwistActionCfg,
        "BoomTipPositionActionCfg": actions_cfg.BoomTipPositionActionCfg,
        "BoomTipVelocityActionCfg": actions_cfg.BoomTipVelocityActionCfg,
    }
    cfg_type = configs[cfg_name]
    cfg = cfg_type(asset_name="robot", chain_name="crane_tip", **extra)
    data = cfg.to_dict()
    assert set(data["method"]) == {"class_type", "solver", "damping_coefficient"}
    assert "IK_OBJECTIVE" not in data
    restored = cfg_type(asset_name="robot", chain_name="crane_tip", **extra)
    restored.from_dict(data)
    restored.validate()
    assert restored.to_dict() == data


@pytest.mark.parametrize("method_type", [PositionIKMethod, DifferentialIKMethod, BoomTipIKMethod])
def test_objective_validation_uses_enum_members_and_symbolic_names(method_type):
    for objective_type in IKObjectiveType:
        if objective_type in method_type.SUPPORTED_OBJECTIVES:
            method_type.validate_objective(objective_type)
        else:
            with pytest.raises(ValueError, match=f"IK objective {objective_type.name!r}"):
                method_type.validate_objective(objective_type)
