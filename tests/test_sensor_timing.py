from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("agxSensor", reason="Source the local AGX Dynamics environment before running sensor timing tests.")

import agxSensor
from camera_output_utils import CameraOutput

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.sensors import CameraSensor, CameraSensorCfg, Lidar, LidarCfg, Sensor, SensorAnchorCfg, SensorCfg


class RecordingSensor(Sensor):
    def _initialize_impl(self):
        self.samples = 0

    def _update_buffers_impl(self):
        self.samples += 1

    @property
    def data(self):
        self._update_outdated_buffers()
        return self.samples


def test_sensor_period_remains_effective_after_first_sample_and_reset():
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=0.1))
    assert sensor.data == 1
    samples = []
    for _ in range(15):
        sensor.update(0.02)
        samples.append(sensor.data)
    assert samples == [1] * 4 + [2] * 5 + [3] * 5 + [4]

    sensor.update(0.08)
    sensor.reset()
    assert sensor.data == 5
    sensor.update(0.02)
    assert sensor.data == 5
    sensor.update(0.08)
    assert sensor.data == 6


def test_sensor_refreshes_only_on_access_and_clears_outdated_flag():
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=0.1))
    sensor.update(0.2)
    assert sensor.samples == 0
    assert sensor.data == 1
    assert sensor.data == 1
    sensor.update(0.08)
    assert sensor.data == 1
    sensor.update(0.02)
    assert sensor.samples == 1
    assert sensor.data == 2


@pytest.mark.parametrize("delay", [1.1, 3.1])
@pytest.mark.parametrize("force_recompute", [False, True])
def test_late_sensor_refresh_preserves_sampling_schedule(delay, force_recompute):
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=1.0))
    assert sensor.data == 1

    sensor.update(delay, force_recompute=force_recompute)
    assert sensor.samples == (2 if force_recompute else 1)
    assert sensor.data == 2
    assert sensor.data == 2
    sensor.update(0.8, force_recompute=force_recompute)
    assert sensor.data == 2
    sensor.update(0.1, force_recompute=force_recompute)
    assert sensor.data == 3


@pytest.mark.parametrize("elapsed", [0.1 - 5e-13, 0.3])
def test_sensor_boundary_rounding_does_not_trigger_an_extra_sample(elapsed):
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=0.1))
    assert sensor.data == 1
    sensor.update(elapsed)
    assert sensor.data == 2
    sensor.update(0.001)
    assert sensor.data == 2
    sensor.update(0.099)
    assert sensor.data == 3


def test_initial_sensor_read_preserves_time_elapsed_since_reset():
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=1.0))
    sensor.update(0.2)
    assert sensor.data == 1
    sensor.update(0.8)
    assert sensor.data == 2

    sensor.reset()
    sensor.update(0.2)
    assert sensor.data == 3
    sensor.update(0.8)
    assert sensor.data == 4


def test_zero_period_samples_every_physics_step():
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor))
    for step in range(1, 5):
        sensor.update(0.02)
        assert sensor.data == step


def test_force_recompute_refreshes_due_buffers_without_data_access():
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=0.1))
    sensor.update(0.0, force_recompute=True)
    assert sensor.samples == 1
    sensor.update(0.08, force_recompute=True)
    assert sensor.samples == 1
    sensor.update(0.02, force_recompute=True)
    assert sensor.samples == 2
    assert sensor.data == 2


def test_lidar_holds_owned_sample_and_handles_empty_returns_and_reset(monkeypatch, sim_ctx):
    import importlib

    lidar_module = importlib.import_module("agxcave.agxenvs.sensors.lidar")
    points = np.ones((2, 4), dtype=np.float32)
    view = SimpleNamespace(size=lambda: len(points), begin=lambda: SimpleNamespace(ptr=lambda: 0))
    sensor = Lidar(LidarCfg(anchor=SensorAnchorCfg(source_type="world"), render_pointcloud=False, update_period=0.1))
    monkeypatch.setattr(sensor, "output", SimpleNamespace(view=lambda: view))
    monkeypatch.setattr(lidar_module, "create_numpy_array", lambda *args: points)

    np.testing.assert_array_equal(sensor.data, points)
    points.fill(2)
    sensor.update(0.08)
    np.testing.assert_array_equal(sensor.data, np.ones((2, 4), dtype=np.float32))
    sensor.update(0.02)
    np.testing.assert_array_equal(sensor.data, points)

    points = np.empty((0, 4), dtype=np.float32)
    sensor.update(0.1)
    assert sensor.data is None
    points = np.full((1, 4), 3.0, dtype=np.float32)
    assert sensor.data is None
    sensor.update(0.1)
    np.testing.assert_array_equal(sensor.data, points)
    points.fill(4)
    sensor.reset()
    np.testing.assert_array_equal(sensor.data, points)


@pytest.mark.parametrize("period", [-0.1, float("inf"), float("nan")])
def test_sensor_rejects_invalid_period(period):
    cfg = SensorCfg(class_type=RecordingSensor)
    cfg.update_period = period
    with pytest.raises(ValueError, match="update_period"):
        cfg.validate()
    with pytest.raises(ValueError, match="update_period"):
        RecordingSensor(cfg)


@pytest.mark.parametrize("depth, trailing_channel", [(False, False), (True, False), (True, True)])
def test_camera_holds_owned_sample_until_due_and_discards_it_on_reset(depth, trailing_channel):
    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, depth_camera=depth, update_period=0.1))
    shape, dtype = ((2, 2), np.float32) if depth else ((2, 2, 3), np.uint8)
    image = np.ones(shape, dtype=dtype)
    output = CameraOutput(image[..., None] if trailing_channel else image)
    sensor._output = output

    np.testing.assert_array_equal(sensor.data, image)
    image.fill(2)
    sensor.update(0.08)
    np.testing.assert_array_equal(sensor.data, np.ones(shape, dtype=dtype))
    sensor.update(0.02)
    np.testing.assert_array_equal(sensor.data, image)

    image.fill(3)
    sensor.reset()
    np.testing.assert_array_equal(sensor.data, image)
    output.image = None
    sensor.reset()
    assert sensor.data.shape == shape
    assert sensor.data.dtype == dtype
    assert not sensor.data.any()


@pytest.mark.parametrize("depth", [False, True])
def test_delayed_initial_camera_read_preserves_sampling_schedule(monkeypatch, depth):
    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, depth_camera=depth, update_period=0.1))
    shape, dtype = ((2, 2), np.float32) if depth else ((2, 2, 3), np.uint8)
    image = np.ones(shape, dtype=dtype)
    sensor._output = CameraOutput(image)

    def capture(render):
        render()
        sensor._latest_frame = sensor._read_frame().copy()

    monkeypatch.setattr(sensor, "_capture_initial_frame", capture)
    sensor.prepare_initial_observation(lambda: None)
    sensor.update(0.12)
    np.testing.assert_array_equal(sensor.data, np.ones(shape, dtype=dtype))

    image.fill(2)
    sensor.update(0.01)
    np.testing.assert_array_equal(sensor.data, np.ones(shape, dtype=dtype))
    sensor.update(0.07)
    np.testing.assert_array_equal(sensor.data, image)


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("has_image", [False, True])
def test_camera_observations_preserve_configured_shape_and_validate_mode(depth, has_image):
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import camera_depth, camera_rgb

    sensor = CameraSensor(CameraSensorCfg(width=5, height=3, depth_camera=depth))
    shape = (3, 5, 1) if depth else (3, 5, 3)
    dtype = np.float32 if depth else np.uint8
    sensor._output = CameraOutput(np.full(shape, 128, dtype=dtype) if has_image else None)
    env = SimpleNamespace(scene=SimpleNamespace(assets={}, sensors={"camera": sensor}), device="cpu")
    entity = SceneEntityCfg(name="camera")

    observation = camera_depth(env, entity) if depth else camera_rgb(env, entity)
    assert observation.shape == (1, 1 if depth else 3, 3, 5)
    assert observation.dtype == torch.float32
    torch.testing.assert_close(
        observation, torch.full_like(observation, (128 if depth else 128 / 255) if has_image else 0)
    )

    with pytest.raises(RuntimeError, match="requested"):
        (camera_rgb if depth else camera_depth)(env, entity)


def test_reset_discards_samples_read_before_relaxation(reset_env):
    state = [0]

    class StateSensor(RecordingSensor):
        def _update_buffers_impl(self):
            self.samples = state[0]

    sensor = StateSensor(SensorCfg(class_type=StateSensor, update_period=1.0))

    def setup(*, mode):
        assert mode == "reset"
        state[0] = 1
        assert sensor.data == 1

    def relax():
        state[0] = 2
        return SimpleNamespace(steps=1, stable=True)

    manager_baselines = []

    def reset_observations():
        manager_baselines.append(sensor.data)
        reset_env.observation_manager.observations = {"policy": sensor.data}
        return {}

    reset_env.scene = SimpleNamespace(
        sensors={"sensor": sensor}, scene_decorator=None, reset=sensor.reset, post_reset_relaxation=relax
    )
    reset_env.event_manager = SimpleNamespace(apply=setup, reset=lambda: {})
    reset_env.observation_manager = SimpleNamespace(
        reset=reset_observations,
    )
    obs, _ = reset_env.reset()
    assert manager_baselines == [2]
    assert obs["policy"] == 2


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("render_delay", [1, 3, None])
@pytest.mark.parametrize("pixel_value", [0, 7])
def test_reset_camera_observation_waits_for_current_frame_without_physics(
    reset_env, sim_ctx, monkeypatch, depth, render_delay, pixel_value
):
    shape, dtype = ((2, 2), np.float32) if depth else ((2, 2, 3), np.uint8)
    sensor = CameraSensor(
        CameraSensorCfg(width=2, height=2, depth_camera=depth, update_period=0.1, show_in_viewer=False)
    )
    import agxRender

    monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=True))
    sensor._ensure_camera_created()

    def assert_synchronization_inherits_default():
        original_default = agxRender.getCameraSensorSynchronousDefault()
        try:
            for synchronous in (False, True):
                agxRender.setCameraSensorSynchronousDefault(synchronous)
                assert agxRender.getCameraSensorSynchronous(sensor.camera) == synchronous
        finally:
            agxRender.setCameraSensorSynchronousDefault(original_default)

    class Output(CameraOutput):
        unread = True
        framerate = None

        def hasUnreadData(self, consume):
            unread = self.unread
            if consume:
                self.unread = False
            return unread

        def setConstantCapture(self, framerate):
            self.framerate = framerate

    class Environment:
        def step(self, dt):
            pytest.fail("Initial camera capture must not step the shared sensor environment")

        def fetchStepResults(self):
            pytest.fail("Initial camera capture must not fetch results from unrelated sensors")

        def updateGraphics(self, render_manager):
            pass

    monkeypatch.setattr(agxSensor.Environment, "getOrCreate", lambda sim: Environment())
    output = Output(np.full(shape, 99, dtype=dtype))
    sensor._output = output
    renders = []

    def render():
        renders.append(True)
        if render_delay is not None and len(renders) % render_delay == 0:
            output.image = np.full(shape, pixel_value, dtype=dtype)
            output.unread = True

    reset_env._sim_ctx.render = render
    reset_env.scene = SimpleNamespace(
        sensors={"camera": sensor},
        scene_decorator=None,
        reset=sensor.reset,
        post_reset_relaxation=lambda: SimpleNamespace(steps=0, stable=True),
    )

    def reset_observations():
        reset_env.observation_manager.observations = {"camera": sensor.data.copy()}
        return {}

    reset_env.observation_manager = SimpleNamespace(reset=reset_observations)
    for _ in range(2):
        output.image = np.full(shape, 99, dtype=dtype)
        output.unread = True
        if render_delay is None:
            with pytest.raises(RuntimeError, match="initial frame"):
                reset_env.reset()
            assert len(renders) == 8
            assert output.framerate == 10
            assert_synchronization_inherits_default()
            # A failed first read must retry capture, rather than return the zero cache.
            render_delay = 1
            np.testing.assert_array_equal(sensor.data, np.full(shape, pixel_value, dtype=dtype))
            assert len(renders) == 9
            assert sim_ctx.sim.getTimeStamp() == 0
            assert output.framerate == 10
            assert_synchronization_inherits_default()
            return
        obs, _ = reset_env.reset()
        np.testing.assert_array_equal(obs["camera"], np.full(shape, pixel_value, dtype=dtype))
        assert reset_env.step_count == 0
        np.testing.assert_array_equal(sensor.data, obs["camera"])
    assert len(renders) == 2 * render_delay
    assert sim_ctx.sim.getTimeStamp() == 0
    assert output.framerate == 10
    assert_synchronization_inherits_default()


@pytest.mark.requires_gpu
@pytest.mark.parametrize("depth", [False, True])
def test_initial_camera_capture_refreshes_moved_geometry_without_sensor_steps(monkeypatch, depth):
    import agx

    from agxcave.agxenvs.assets.rigid_body import RigidBody
    from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target: BoxRigidBodyCfg = BoxRigidBodyCfg(
            name="target",
            color=(1.0, 0.0, 0.0),
            motion_control="static",
            init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(3.0, 0.0, 0.0)),
        )
        camera: CameraSensorCfg = CameraSensorCfg(
            width=32,
            height=24,
            depth_camera=depth,
            show_in_viewer=False,
            eye_relative=(0.0, 0.0, 0.0),
            center_relative=(1.0, 0.0, 0.0),
        )

    def reject_sensor_step(environment, dt):
        pytest.fail("Initial camera capture must not step the shared sensor environment")

    monkeypatch.setattr(agxSensor.Environment, "step", reject_sensor_step)
    context = SimulationContext(SimulationCfg(headless=True, render_interval=1), agx_args=[])
    scene = None
    try:
        scene = InteractiveScene(SceneCfg(), context)
        sensor = scene.sensors["camera"]
        assert isinstance(sensor, CameraSensor)
        target = scene.assets["target"]
        assert isinstance(target, RigidBody)
        images = []
        for distance in (3.0, 5.0):
            scene.reset()
            target.body.setPosition(agx.Vec3(distance, 0.0, 0.0))
            sensor.prepare_initial_observation(context.render)
            image = sensor.data.copy()
            assert context.sim.getTimeStamp() == 0
            if depth:
                assert image[12, 16] == pytest.approx(distance - 0.5, abs=0.1)
            else:
                red, green, blue = image[12, 16]
                assert red > green and red > blue, "Expected the red target box in every initial camera frame"
            images.append(image)
        assert not np.array_equal(images[0], images[1]), "Camera returned the frame from before the target moved"
    finally:
        if scene is not None:
            scene.close()
        context.close()


@pytest.mark.parametrize("create_before_capture", [False, True])
def test_camera_requires_render_context_for_initial_capture(sim_ctx, monkeypatch, create_before_capture):
    import agxRender

    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, show_in_viewer=False))
    monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=False))
    if create_before_capture:
        np.testing.assert_array_equal(sensor.data, np.zeros((2, 2, 3), dtype=np.uint8))
        assert sensor._output is not None
    output = sensor._output
    sensor.prepare_initial_observation(sim_ctx.render)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="active agxRender session"):
            _ = sensor.data
        assert sensor._output is output


def test_camera_does_not_require_render_context_for_shape_sampling(sim_ctx, monkeypatch):
    import agxRender

    readiness_checks = []

    def render_status():
        readiness_checks.append(True)
        return SimpleNamespace(renderContextReady=False)

    monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", render_status)
    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, show_in_viewer=False))
    for _ in range(3):
        sensor.reset()
        np.testing.assert_array_equal(sensor.data, np.zeros((2, 2, 3), dtype=np.uint8))
    assert readiness_checks == []


def test_reset_does_not_initialize_unused_camera(reset_env):
    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, show_in_viewer=False))
    reset_env.scene = SimpleNamespace(
        sensors={"camera": sensor},
        scene_decorator=None,
        reset=sensor.reset,
        post_reset_relaxation=lambda: SimpleNamespace(steps=0, stable=True),
    )
    reset_env.reset()
    assert sensor._output is None


@pytest.mark.parametrize("depth", [False, True])
def test_reset_can_read_camera_observations_with_rendering_disabled(reset_env, sim_ctx, monkeypatch, depth):
    import agxRender

    monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=False))
    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, depth_camera=depth, show_in_viewer=False))
    reset_env._sim_ctx = sim_ctx
    reset_env.scene = SimpleNamespace(
        sensors={"camera": sensor},
        scene_decorator=None,
        reset=sensor.reset,
        post_reset_relaxation=lambda: SimpleNamespace(steps=0, stable=True),
    )

    def reset_observations():
        reset_env.observation_manager.observations = {"camera": sensor.data.copy()}
        return {}

    reset_env.observation_manager = SimpleNamespace(reset=reset_observations)
    shape, dtype = ((2, 2), np.float32) if depth else ((2, 2, 3), np.uint8)
    for _ in range(2):
        sensor._latest_frame.fill(99)
        obs, _ = reset_env.reset()
        np.testing.assert_array_equal(obs["camera"], np.zeros(shape, dtype=dtype))
        assert obs["camera"].dtype == dtype
        assert sim_ctx.app is None
        assert sim_ctx.sim.getTimeStamp() == 0


@pytest.mark.parametrize("render_interval", [0, 3])
@pytest.mark.parametrize("with_action", [False, True])
def test_environment_advances_sensor_clock_after_each_physics_step(render_interval, with_action):
    sensor = RecordingSensor(SensorCfg(class_type=RecordingSensor, update_period=0.1))
    assert sensor.data == 1
    physics_steps = []

    def step_simulation(*, render):
        physics_steps.append(render)
        assert sensor.data == 1 + (len(physics_steps) - 1) // 5

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    # The context timestep can differ from the task config when wrapping an existing simulation.
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.01, render_interval=render_interval), decimation=5)
    env._sim_ctx = SimpleNamespace(step=step_simulation, dt=0.02, device=torch.device("cpu"))
    env.scene = SimpleNamespace(sensors={"sensor": sensor}, scene_decorator=None)
    env.action_manager = SimpleNamespace(process_action=lambda action: None, apply_action=lambda: None)
    env.observation_manager = SimpleNamespace(compute=lambda: {"policy": sensor.data})
    for name in ("teleoperation", "termination", "reward", "cost", "command", "curriculum"):
        setattr(env, f"{name}_manager", None)
    env._sim_step_count = env.step_count = env.total_step_count = 0
    env.reward = 0.0
    env.extras = {}
    env._last_obs = {"policy": 0}

    obs = env._last_obs
    for _ in range(2 if with_action else 10):
        obs, *_ = env.step(torch.zeros(1) if with_action else None)

    assert len(physics_steps) == 10
    assert sensor.data == 3
    if with_action:
        assert obs["policy"] == 3
