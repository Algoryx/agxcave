"""Exercise the ideal force/torque sensor with a native AGX lock and observer."""

import agx
import numpy as np
import pytest
import torch

from agxcave.agxenvs.assets import BoxRigidBodyCfg
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.sensors import ForceTorqueSensor, ForceTorqueSensorCfg
from agxcave.agxenvs.utils.configclass import configclass


@pytest.fixture
def lock_fixture(simulation):
    base, load = agx.RigidBody(), agx.RigidBody()
    base.setName("base")
    base.setMotionControl(agx.RigidBody.STATIC)
    load.setName("load")
    load.getMassProperties().setMass(2.0)
    assert simulation.add(base)
    assert simulation.add(load)

    lock = agx.LockJoint(base, load, agx.Vec3(0, 0, 0.1))
    lock.setName("lock")
    assert simulation.add(lock)

    transform = agx.AffineMatrix4x4()
    transform.setTranslate(agx.Vec3(0.25, 0, 0))
    transform.setRotate(agx.Quat(np.pi / 2, agx.Vec3(0, 0, 1)))
    observer = agx.ObserverFrame("observer", load, transform)
    assert simulation.add(observer)

    # Return a borrowed handle so the fixture does not keep a removed lock alive.
    return simulation.getLockJoint("lock"), load


@configclass
class WrenchSceneCfg(InteractiveSceneCfg):
    wrench: ForceTorqueSensorCfg = ForceTorqueSensorCfg(
        constraint_name="lock", body_name="load", reference_frame_name="observer"
    )


def test_scene_sensor_reports_raw_reaction_in_observer_axes(sim_ctx, simulation, lock_fixture):
    scene = InteractiveScene(WrenchSceneCfg(), sim_ctx)
    try:
        sensor = scene.sensors["wrench"]
        assert isinstance(sensor, ForceTorqueSensor)
        assert not sensor.data.valid
        assert sensor.data.wrench is None
        _, load = lock_fixture
        for _ in range(100):
            load.addForce(agx.Vec3(11, -17, 0))
            load.addTorque(agx.Vec3(3, 5, -7))
            sim_ctx.step()
            sensor.update(sim_ctx.dt)

        sample = sensor.data
        assert simulation.getUniformGravity().z() == pytest.approx(-9.80665)
        assert sample.valid
        assert sample.time == pytest.approx(simulation.getTimeStamp())
        # At the COM the world reaction is (-11, 17, 19.6133) N and
        # (-3, -5, 7) N·m. Shifting the origin +0.25 m along world X adds
        # (0, 4.903325, -4.25) N·m. A +90° yaw maps (x, y, z) to (y, -x, z).
        assert sample.wrench == pytest.approx([17, 11, 19.6133, -0.096675, 3, 2.75], abs=1e-3)
    finally:
        scene.close()


@pytest.mark.parametrize("eager", [False, True])
def test_scene_sensor_holds_samples_until_due_and_releases_the_lock(sim_ctx, lock_fixture, eager):
    lock, _ = lock_fixture
    cfg = WrenchSceneCfg()
    cfg.wrench.update_period = 2 * sim_ctx.dt
    assert not lock.getEnableComputeForces()
    scene = InteractiveScene(cfg, sim_ctx)
    sensor = scene.sensors["wrench"]
    assert isinstance(sensor, ForceTorqueSensor)
    try:
        assert not sensor.data.valid

        def step():
            sim_ctx.step()
            sensor.update(sim_ctx.dt, force_recompute=eager)

        step()
        assert not sensor.data.valid
        step()
        first = sensor.data
        assert first.valid
        assert first.time == pytest.approx(2 * sim_ctx.dt)

        lock.setEnable(False)
        step()
        assert sensor.data is first
        step()
        assert not sensor.data.valid
        assert sensor.data.time == pytest.approx(4 * sim_ctx.dt)
        lock.setEnable(True)
        step()
        step()
        assert sensor.data.valid

        scene.reset()
        assert not sensor.data.valid
        assert sensor.data.time == pytest.approx(6 * sim_ctx.dt)
        step()
        assert not sensor.data.valid
        step()
        assert sensor.data.valid
        assert sensor.data.time == pytest.approx(8 * sim_ctx.dt)
    finally:
        scene.close()
    scene.close()
    assert not lock.getEnableComputeForces()
    step()
    assert not sensor.data.valid


def test_wrench_uses_observer_pose_at_first_due_read(sim_ctx, simulation, lock_fixture):
    scene = InteractiveScene(WrenchSceneCfg(), sim_ctx)
    try:
        sensor = scene.sensors["wrench"]
        assert isinstance(sensor, ForceTorqueSensor)
        observer = simulation.getObserverFrame("observer")
        assert observer is not None
        for _ in range(10):
            sim_ctx.step()
            sensor.update(sim_ctx.dt)

        original_position = observer.getPosition()
        observer.setPosition(original_position + agx.Vec3(0.1, 0, 0))
        sample = sensor.data
        assert sample.wrench is not None
        # The extra +0.1 m world-X offset adds +0.1 * Fz about world Y (local X).
        assert sample.wrench[3] == pytest.approx(0.35 * sample.wrench[2], abs=1e-3)

        observer.setPosition(original_position)
        assert sensor.data is sample
    finally:
        scene.close()


@pytest.mark.parametrize("relax", [False, True])
def test_initial_observation_uses_fresh_wrench_only_if_relaxation_stepped(sim_ctx, lock_fixture, reset_env, relax):
    @configclass
    class ResetSceneCfg(WrenchSceneCfg):
        static_box: BoxRigidBodyCfg = BoxRigidBodyCfg(
            motion_control="static", enable_collisions=False, relaxation=RelaxationCfg()
        )

    cfg = ResetSceneCfg()
    cfg.reset_relaxation.enabled = relax
    cfg.wrench.update_period = 2 * sim_ctx.dt
    scene = InteractiveScene(cfg, sim_ctx)
    try:
        sensor = scene.sensors["wrench"]
        assert isinstance(sensor, ForceTorqueSensor)

        def observe_wrench(env) -> torch.Tensor:
            wrench = sensor.data.wrench
            return torch.tensor([[0.0, 0.0] if wrench is None else [1.0, wrench[2]]], dtype=torch.float32)

        @configclass
        class ObservationsCfg:
            @configclass
            class PolicyCfg(ObservationGroupCfg):
                force: ObservationTermCfg = ObservationTermCfg(func=observe_wrench)

            policy: PolicyCfg = PolicyCfg()

        reset_env.scene = scene
        reset_env.observation_manager = ObservationManager(ObservationsCfg(), reset_env)
        _, load = lock_fixture
        for _ in range(2):
            sim_ctx.step()
            sensor.update(sim_ctx.dt)
        assert sensor.data.valid
        load.getMassProperties().setMass(4.0)

        observations, info = reset_env.reset()

        assert info["extras"]["log"]["ResetRelaxation/steps"] == (2 if relax else 0)
        assert sensor.data.time == 0.0
        valid, force_z = observations["policy"].tolist()[0]
        assert valid == float(relax)
        assert force_z == pytest.approx(4.0 * 9.80665 if relax else 0.0, abs=1e-2)
    finally:
        scene.close()


def test_sensor_config_uses_shared_validation():
    with pytest.raises(ValueError, match="update_period"):
        WrenchSceneCfg().wrench.replace(update_period=-1.0).validate()
    with pytest.raises(ValueError, match="body_name"):
        WrenchSceneCfg().wrench.replace(body_name=" ").validate()


def test_shared_lock_force_computation_survives_closing_one_sensor(sim_ctx, lock_fixture):
    lock, _ = lock_fixture

    @configclass
    class SharedLockSceneCfg(WrenchSceneCfg):
        second_wrench: ForceTorqueSensorCfg = WrenchSceneCfg().wrench.copy()

    scene = InteractiveScene(SharedLockSceneCfg(), sim_ctx)
    try:
        scene.sensors["wrench"].close()
        assert lock.getEnableComputeForces()
        sensor = scene.sensors["second_wrench"]
        assert isinstance(sensor, ForceTorqueSensor)
        sim_ctx.step()
        sensor.update(sim_ctx.dt)
        assert sensor.data.valid
    finally:
        scene.close()
    assert not lock.getEnableComputeForces()


def test_removed_lock_does_not_report_a_previous_solution(sim_ctx, simulation, lock_fixture):
    lock, _ = lock_fixture
    scene = InteractiveScene(WrenchSceneCfg(), sim_ctx)
    try:
        sensor = scene.sensors["wrench"]
        assert isinstance(sensor, ForceTorqueSensor)
        sim_ctx.step()
        sensor.update(sim_ctx.dt)
        assert sensor.data.valid

        assert simulation.remove(lock)
        sim_ctx.step()
        sensor.update(sim_ctx.dt)
        assert not sensor.data.valid
        assert sensor.data.time == pytest.approx(simulation.getTimeStamp())
    finally:
        scene.close()


def test_sensor_rejects_a_non_lock_constraint(simulation, lock_fixture):
    _, load = lock_fixture
    hinge = agx.Hinge(load, agx.Frame())
    hinge.setName("hinge")
    assert simulation.add(hinge)
    cfg = WrenchSceneCfg().wrench.replace(constraint_name="hinge")
    with pytest.raises(RuntimeError, match="LockJoint 'hinge' not found"):
        ForceTorqueSensor(cfg)


def test_sensor_rejects_a_body_that_is_not_connected(simulation, lock_fixture):
    body = agx.RigidBody()
    body.setName("unconnected")
    assert simulation.add(body)
    cfg = WrenchSceneCfg().wrench.replace(body_name="unconnected")
    with pytest.raises(ValueError, match="not connected"):
        ForceTorqueSensor(cfg)


def test_scene_sensor_reports_inertial_reaction_on_accelerating_body(sim_ctx, simulation, lock_fixture):
    lock, _ = lock_fixture
    base = lock.getBodyAt(0)
    base.setMotionControl(agx.RigidBody.DYNAMICS)
    base.getMassProperties().setMass(2.0)
    simulation.setGravityField(agx.UniformGravityField(agx.Vec3()))

    scene = InteractiveScene(WrenchSceneCfg(), sim_ctx)
    try:
        sensor = scene.sensors["wrench"]
        assert isinstance(sensor, ForceTorqueSensor)
        for _ in range(100):
            base.addForce(agx.Vec3(24, 0, 0))
            sim_ctx.step()
            sensor.update(sim_ctx.dt)

        # The 4 kg pair accelerates at 6 m/s². The lock transmits 12 N
        # along world X to the unloaded 2 kg body, along observer −Y.
        assert sensor.data.wrench == pytest.approx([0, -12, 0, 0, 0, 0], abs=1e-3)
    finally:
        scene.close()
