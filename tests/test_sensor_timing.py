from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

pytest.importorskip("agxSensor", reason="Source the local AGX Dynamics environment before running sensor timing tests.")

import agxRender
import agxSensor
from camera_output_utils import TEST_CAMERA_CFG, CameraOutput

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import (
    CommandManager,
    CostManager,
    CurriculumManager,
    RewardManager,
    TeleoperationManager,
    TerminationManager,
)
from agxcave.agxenvs.sensors import Lidar, LidarCfg, OpenPLXCamera, OpenPLXCameraCfg, Sensor, SensorAnchorCfg, SensorCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg, SceneDecoratorCfg
from agxcave.agxenvs.scene.scene_decorator import StepContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass

RESET_CAMERA_CFG = TEST_CAMERA_CFG.replace(plx_cfg=TEST_CAMERA_CFG.plx_cfg.replace(model_name="ResetCamera"))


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


@pytest.mark.parametrize("output_name", ["color_output", "depth_output", "stereo_depth_output"])
def test_camera_holds_owned_sample_until_due_and_discards_it_on_reset(sim_ctx, monkeypatch, output_name):
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=(output_name,), update_period=0.1))
        cleanup.callback(sensor.close)
        shape, dtype = ((32, 64, 3), np.uint8) if output_name == "color_output" else ((32, 64, 1), np.float32)
        image = np.ones(shape, dtype=dtype)
        output = CameraOutput(output_name, image)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.read_as_memoryview)

        np.testing.assert_array_equal(sensor.data[output_name], image)
        image.fill(2)
        sensor.update(0.08)
        np.testing.assert_array_equal(sensor.data[output_name], np.ones(shape, dtype=dtype))
        sensor.update(0.02)
        np.testing.assert_array_equal(sensor.data[output_name], image)

        image.fill(3)
        sensor.reset()
        np.testing.assert_array_equal(sensor.data[output_name], image)
        output.image = None
        sensor.reset()
        assert sensor.data[output_name] is None


@pytest.mark.parametrize("hold_last_frame", [False, True])
def test_camera_reset_discards_unread_outputs(sim_ctx, monkeypatch, hold_last_frame):
    names = ("color_output", "depth_output")
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=names, hold_last_frame=hold_last_frame))
        cleanup.callback(sensor.close)
        outputs = {name: CameraOutput(name, None) for name in names}
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", lambda name: outputs[name].consume(name))

        def capture(value):
            for name, output in outputs.items():
                shape = (32, 64, sensor.get_channel_count(name))
                output.image = np.full(shape, value, dtype=sensor.get_channel_type(name))

        capture(1)
        sensor.reset()
        for name in names:
            assert sensor.data[name] is None

        capture(2)
        sensor.update(0.02)
        for name in names:
            np.testing.assert_array_equal(sensor.data[name], 2)

        capture(3)
        sensor.reset_after_relaxation(steps=1)
        for name in names:
            assert sensor.data[name] is None


@pytest.mark.parametrize("hold_last_frame", [False, True])
def test_camera_hold_last_frame(sim_ctx, monkeypatch, hold_last_frame):
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG.replace(hold_last_frame=hold_last_frame))
        cleanup.callback(sensor.close)
        output = CameraOutput("color_output", None)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.read_as_memoryview)
        assert sensor.data[output.name] is None

        first = np.full((32, 64, 3), 1, dtype=np.uint8)
        output.image = first
        sensor.update(0.02)
        np.testing.assert_array_equal(sensor.data[output.name], first)

        output.image = None
        sensor.update(0.02)
        if hold_last_frame:
            np.testing.assert_array_equal(sensor.data[output.name], first)
        else:
            assert sensor.data[output.name] is None

        second = np.full_like(first, 2)
        output.image = second
        sensor.update(0.02)
        np.testing.assert_array_equal(sensor.data[output.name], second)

        output.image = None
        sensor.reset()
        assert sensor.data[output.name] is None


def test_bucket_camera_holds_reset_frame_until_next_capture(sim_ctx, monkeypatch):
    from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_vision_cfg import RockCapturingVisionEnvCfg

    cfg = RockCapturingVisionEnvCfg()
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(cfg.scene.bucket_camera.replace(anchor=SensorAnchorCfg()))
        cleanup.callback(sensor.close)
        output = CameraOutput("color_output", None)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.consume)
        monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=True))
        initial = np.full((480, 640, 3), 64, dtype=np.uint8)

        def render():
            output.image = initial

        sensor.reset()
        sensor.prepare_initial_observation(render)
        np.testing.assert_array_equal(sensor.data[output.name], initial)
        sensor.update(cfg.sim.dt)
        np.testing.assert_array_equal(sensor.data[output.name], initial)

        fresh = np.full_like(initial, 128)
        output.image = fresh
        sensor.update(cfg.sim.dt)
        np.testing.assert_array_equal(sensor.data[output.name], fresh)


@pytest.mark.parametrize("depth", [False, True])
def test_delayed_initial_camera_read_preserves_sampling_schedule(sim_ctx, monkeypatch, depth):
    name = "depth_output" if depth else "color_output"
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(RESET_CAMERA_CFG.replace(output_names=(name,), update_period=0.1))
        cleanup.callback(sensor.close)
        shape, dtype = ((24, 32, 1), np.float32) if depth else ((24, 32, 3), np.uint8)
        image = np.ones(shape, dtype=dtype)
        output = CameraOutput(name, image)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.read_as_memoryview)
        monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=True))
        sensor.prepare_initial_observation(lambda: None)
        sensor.update(0.12)
        np.testing.assert_array_equal(sensor.data[name], np.ones(shape, dtype=dtype))

        image.fill(2)
        sensor.update(0.01)
        np.testing.assert_array_equal(sensor.data[name], np.ones(shape, dtype=dtype))
        sensor.update(0.07)
        np.testing.assert_array_equal(sensor.data[name], image)


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("has_image", [False, True])
def test_camera_observations_preserve_configured_shape_and_validate_mode(sim_ctx, monkeypatch, depth, has_image):
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import camera, camera_depth, camera_rgb

    output_name = "depth_output" if depth else "color_output"
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=(output_name,)))
        cleanup.callback(sensor.close)
        shape = (32, 64, 1) if depth else (32, 64, 3)
        dtype = np.float32 if depth else np.uint8
        output = CameraOutput(output_name, np.full(shape, 128, dtype=dtype) if has_image else None)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.read_as_memoryview)
        env = cast(
            ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(assets={}, sensors={"camera": sensor}), device="cpu")
        )
        entity = SceneEntityCfg(name="camera")

        raw = camera(env, entity, output_name)
        expected_shape = (1, shape[2], shape[0], shape[1])
        expected_raw = torch.full(
            expected_shape, 128 if has_image else 0, dtype=torch.float32 if depth else torch.uint8
        )
        torch.testing.assert_close(raw, expected_raw)

        observation = (camera_depth if depth else camera_rgb)(env, entity, output_name)
        assert observation.shape == expected_shape
        assert observation.dtype == torch.float32
        torch.testing.assert_close(
            observation, torch.full_like(observation, (128 if depth else 128 / 255) if has_image else 0)
        )

        with pytest.raises(RuntimeError, match="output should have"):
            (camera_rgb if depth else camera_depth)(env, entity, output_name)


@pytest.fixture
def depth_camera_env():
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

    depths = np.array([0.1, 0.5, 2.5, 8.0, 3_073_870.5, np.nan, np.inf, -np.inf], dtype=np.float32)
    sensor = SimpleNamespace(data={"depth_output": depths.copy().reshape(1, -1, 1)})
    env = cast(ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(sensors={"camera": sensor}), device="cpu"))
    return env, SceneEntityCfg(name="camera"), depths


def test_camera_depth_filters_measurements_before_optional_normalization(depth_camera_env):
    from agxcave.agxenvs.mdp.observations import camera_depth

    env, entity, depths = depth_camera_env
    filtered = camera_depth(env, entity, "depth_output", invalid_value=0.0, valid_depth_range=(0.5, 8.0))
    expected = torch.tensor([0.0, 0.5, 2.5, 8.0, 0.0, 0.0, 0.0, 0.0]).reshape(1, 1, 1, -1)
    torch.testing.assert_close(filtered, expected)

    normalized = camera_depth(
        env, entity, "depth_output", max_depth=5.0, invalid_value=1.0, valid_depth_range=(0.5, 8.0)
    )
    torch.testing.assert_close(normalized.flatten(), torch.tensor([0.2, 0.1, 0.5, 1.0, 0.2, 0.2, 0.2, 0.2]))

    unfiltered = camera_depth(env, entity, "depth_output", invalid_value=0.0)
    torch.testing.assert_close(unfiltered.flatten(), torch.from_numpy(np.where(np.isfinite(depths), depths, 0.0)))
    raw = camera_depth(env, entity, "depth_output")
    torch.testing.assert_close(raw.flatten(), torch.from_numpy(depths), equal_nan=True)


@pytest.mark.parametrize(
    "bounds",
    [(-1.0, 8.0), (2.0, 2.0), (8.0, 2.0), (np.nan, 8.0), (0.0, np.inf)],
)
def test_camera_depth_rejects_invalid_range(depth_camera_env, bounds):
    from agxcave.agxenvs.mdp.observations import camera_depth

    env, entity, _ = depth_camera_env
    with pytest.raises(ValueError, match="valid_depth_range"):
        camera_depth(env, entity, "depth_output", invalid_value=0.0, valid_depth_range=bounds)


def test_camera_depth_range_requires_replacement(depth_camera_env):
    from agxcave.agxenvs.mdp.observations import camera_depth

    env, entity, _ = depth_camera_env
    with pytest.raises(ValueError, match="invalid_value"):
        camera_depth(env, entity, "depth_output", valid_depth_range=(0.0, 8.0))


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
        sensors={"sensor": sensor},
        scene_decorator=None,
        reset=sensor.reset,
        post_reset_relaxation=relax,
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
    with CleanupStack() as cleanup:
        name = "depth_output" if depth else "color_output"
        shape, dtype = ((24, 32, 1), np.float32) if depth else ((24, 32, 3), np.uint8)
        sensor = OpenPLXCamera(RESET_CAMERA_CFG.replace(output_names=(name,), update_period=0.1))
        cleanup.callback(sensor.close)
        monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=True))
        original_default = agxRender.getCameraSensorSynchronousDefault()

        class Environment:
            def step(self, dt):
                pytest.fail("Initial camera capture must not step the shared sensor environment")

            def fetchStepResults(self):
                pytest.fail("Initial camera capture must not fetch results from unrelated sensors")

            def updateGraphics(self, render_manager):
                pass

        monkeypatch.setattr(sensor, "_environment", Environment())
        output = CameraOutput(name, None)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.consume)
        renders = []

        scene_viewer = object()

        def render(*, viewer):
            assert viewer is scene_viewer
            renders.append(True)
            if render_delay is not None and len(renders) % render_delay == 0:
                output.image = np.full(shape, pixel_value, dtype=dtype)

        reset_env._sim_ctx.render_interval = 1
        reset_env._sim_ctx.render = render
        reset_env.scene = SimpleNamespace(
            sensors={"camera": sensor},
            scene_decorator=None,
            viewer=scene_viewer,
            reset=sensor.reset,
            post_reset_relaxation=lambda: SimpleNamespace(steps=0, stable=True),
        )

        def reset_observations():
            frame = sensor.data[name]
            assert frame is not None, "Expected a fresh camera frame after reset"
            reset_env.observation_manager.observations = {"camera": frame.copy()}
            return {}

        reset_env.observation_manager = SimpleNamespace(reset=reset_observations)
        for _ in range(2):
            output.image = np.full(shape, 99, dtype=dtype)
            if render_delay is None:
                with pytest.raises(RuntimeError, match="initial frame"):
                    reset_env.reset()
                assert len(renders) == 8
                assert agxRender.getCameraSensorSynchronousDefault() == original_default
                # A failed first read must retry capture, rather than return the zero cache.
                render_delay = 1
                np.testing.assert_array_equal(sensor.data[name], np.full(shape, pixel_value, dtype=dtype))
                assert len(renders) == 9
                assert sim_ctx.sim.getTimeStamp() == 0
                assert agxRender.getCameraSensorSynchronousDefault() == original_default
                return
            obs, _ = reset_env.reset()
            np.testing.assert_array_equal(obs["camera"], np.full(shape, pixel_value, dtype=dtype))
            assert reset_env.step_count == 0
            np.testing.assert_array_equal(sensor.data[name], obs["camera"])
        assert len(renders) == 2 * render_delay
        assert sim_ctx.sim.getTimeStamp() == 0
        assert agxRender.getCameraSensorSynchronousDefault() == original_default


def test_initial_camera_capture_collects_outputs_across_renders(sim_ctx, monkeypatch):
    names = ("color_output", "depth_output", "stereo_depth_output")
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(RESET_CAMERA_CFG.replace(output_names=names))
        cleanup.callback(sensor.close)
        monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=True))
        outputs = {name: CameraOutput(name, None) for name in names}
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", lambda name: outputs[name].consume(name))
        renders = []

        def render():
            name = names[len(renders)]
            renders.append(name)
            shape = (24, 32, sensor.get_channel_count(name))
            outputs[name].image = np.full(shape, len(renders), dtype=sensor.get_channel_type(name))

        sensor.prepare_initial_observation(render)
        for index, name in enumerate(names, 1):
            np.testing.assert_array_equal(sensor.data[name], index)
        assert renders == list(names)


@pytest.mark.requires_gpu
@pytest.mark.parametrize("depth", [False, True])
def test_initial_camera_capture_refreshes_moved_geometry_without_sensor_steps(monkeypatch, depth):
    import agx

    from agxcave.agxenvs.assets.rigid_body import RigidBody
    from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target: BoxRigidBodyCfg = BoxRigidBodyCfg(
            name="target",
            color=(1.0, 0.0, 0.0),
            motion_control="static",
            init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(3.0, 0.0, 0.0)),
        )
        camera: OpenPLXCameraCfg = RESET_CAMERA_CFG.replace(output_names=("color_output", "depth_output"))

    def reject_sensor_step(environment, dt):
        pytest.fail("Initial camera capture must not step the shared sensor environment")

    monkeypatch.setattr(agxSensor.Environment, "step", reject_sensor_step)
    with CleanupStack() as cleanup:
        context = SimulationContext(SimulationCfg(headless=True, render_interval=1), agx_args=[])
        cleanup.callback(context.close)
        scene = InteractiveScene(SceneCfg(), context)
        cleanup.callback(scene.close)
        sensor = scene.sensors["camera"]
        assert isinstance(sensor, OpenPLXCamera)
        target = scene.assets["target"]
        assert isinstance(target, RigidBody)
        images = []
        for distance in (3.0, 5.0):
            scene.reset()
            target.body.setPosition(agx.Vec3(distance, 0.0, 0.0))
            sensor.prepare_initial_observation(context.render)
            image = sensor.data["depth_output" if depth else "color_output"]
            assert image is not None
            assert context.sim.getTimeStamp() == 0
            if depth:
                assert image[12, 16, 0] == pytest.approx(distance - 0.5, abs=0.1)
            else:
                red, green, blue = image[12, 16]
                assert red > green and red > blue, "Expected the red target box in every initial camera frame"
            images.append(image)
        assert not np.array_equal(images[0], images[1]), "Camera returned the frame from before the target moved"


@pytest.mark.parametrize("read_before_capture", [False, True])
def test_camera_requires_render_context_for_initial_capture(sim_ctx, monkeypatch, read_before_capture):
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG)
        cleanup.callback(sensor.close)
        monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=False))
        if read_before_capture:
            assert sensor.data == {"color_output": None}
        control = sensor._control_interface
        sensor.prepare_initial_observation(sim_ctx.render)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="active agxRender session"):
                _ = sensor.data
            assert sensor._control_interface is control


def test_camera_does_not_require_render_context_for_shape_sampling(sim_ctx, monkeypatch):
    readiness_checks = []

    def render_status():
        readiness_checks.append(True)
        return SimpleNamespace(renderContextReady=False)

    monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", render_status)
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG)
        cleanup.callback(sensor.close)
        for _ in range(3):
            sensor.reset()
            assert sensor.data == {"color_output": None}
        assert readiness_checks == []


def test_reset_does_not_render_unused_camera(reset_env, sim_ctx, monkeypatch):
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG)
        cleanup.callback(sensor.close)
        reset_env._sim_ctx.render_interval = 1
        reset_env.scene = SimpleNamespace(
            sensors={"camera": sensor},
            scene_decorator=None,
            viewer=None,
            reset=sensor.reset,
            post_reset_relaxation=lambda: SimpleNamespace(steps=0, stable=True),
        )
        monkeypatch.setattr(sensor, "_request_capture", lambda: pytest.fail("Unused camera requested capture"))
        reset_env._sim_ctx.render = lambda *, viewer: pytest.fail("Unused camera rendered")
        reset_env.reset()


@pytest.mark.parametrize("depth", [False, True])
def test_reset_can_read_camera_observations_with_rendering_disabled(reset_env, sim_ctx, monkeypatch, depth):
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import camera

    monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=False))
    name = "depth_output" if depth else "color_output"
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(RESET_CAMERA_CFG.replace(output_names=(name,)))
        cleanup.callback(sensor.close)
        reset_env._sim_ctx = sim_ctx
        reset_env.scene = SimpleNamespace(
            sensors={"camera": sensor},
            scene_decorator=None,
            reset=sensor.reset,
            post_reset_relaxation=lambda: SimpleNamespace(steps=0, stable=True),
        )

        def reset_observations():
            reset_env.observation_manager.observations = {
                "camera": camera(reset_env, SceneEntityCfg(name="camera"), name)
            }
            return {}

        reset_env.observation_manager = SimpleNamespace(reset=reset_observations)
        shape, dtype = ((1, 1, 24, 32), torch.float32) if depth else ((1, 3, 24, 32), torch.uint8)
        for _ in range(2):
            sensor._latest_data[name] = np.full((24, 32, shape[1]), 99)
            obs, _ = reset_env.reset()
            torch.testing.assert_close(obs["camera"], torch.zeros(shape, dtype=dtype))
            assert sim_ctx.app is None
            assert sim_ctx.sim.getTimeStamp() == 0


@pytest.fixture
def sensor_scene(sim_ctx):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(
            actions_to_screen=True, observations_to_screen=True, rewards_to_screen=True
        )
        sensor: SensorCfg = SensorCfg(class_type=RecordingSensor, update_period=0.1)

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        yield scene


@pytest.mark.parametrize("render_interval", [0, 1, 3])
@pytest.mark.parametrize("decimation", [1, 4, 5])
@pytest.mark.parametrize("with_action", [False, True])
def test_environment_advances_sensor_clock_after_each_physics_step(
    render_interval, decimation, with_action, sensor_scene, monkeypatch
):
    sensor = sensor_scene.sensors["sensor"]
    assert sensor.data == 1
    physics_steps = []
    scene_updates = []
    term_reads = []
    calls = []
    keybind_info = ("Space: pause",)

    def active_terms(name):
        # Overlays consume the previous policy state, after physics and sensor updates.
        assert calls[-1] == "step"
        assert sensor.data == 1 + len(physics_steps) // 5
        term_reads.append((name, len(physics_steps), env.step_count))
        return [(name, [float(len(physics_steps)), float(env.step_count)])]

    def step_simulation(*, render, viewer):
        calls.append("step")
        physics_steps.append(render)
        assert sensor.data == 1 + (len(physics_steps) - 1) // 5

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    # The context timestep can differ from the task config when wrapping an existing simulation.
    env.cfg = SimpleNamespace(
        sim=SimpleNamespace(dt=0.01, render_interval=render_interval), decimation=decimation, costs=None
    )
    env._sim_ctx = SimpleNamespace(step=step_simulation, dt=0.02, device=torch.device("cpu"))
    env.scene = sensor_scene
    monkeypatch.setattr(sensor_scene, "update_overlay", scene_updates.append)
    env.action_manager = SimpleNamespace(
        process_action=lambda action: calls.append("process"),
        apply_action=lambda: calls.append("apply"),
        get_active_iterable_terms=lambda: active_terms("action"),
    )
    env.observation_manager = SimpleNamespace(
        compute=lambda: calls.append("observe") or {"policy": sensor.data},
        get_active_iterable_terms=lambda: active_terms("observation"),
    )
    env.command_manager = CommandManager({}, env)
    env.reward_manager = RewardManager({}, env)
    monkeypatch.setattr(env.reward_manager, "get_active_iterable_terms", lambda: active_terms("reward"))
    env.termination_manager = TerminationManager({}, env)
    env.teleoperation_manager = TeleoperationManager(None, env)
    monkeypatch.setattr(env.teleoperation_manager, "compute", lambda: (None, {"keybind_info": keybind_info}))
    env.cost_manager = CostManager(None, env)
    env.curriculum_manager = CurriculumManager(None, env)
    env._sim_step_count = env.step_count = env.total_step_count = 0
    env.reward = 0.0
    env.extras = {}
    env._last_obs = {"policy": 0}

    obs = env._last_obs
    policy_steps = 2 if with_action else 0
    tick_count = policy_steps * decimation + 1 if with_action else 10
    expected_overlays = []
    expected_reads = []
    for index in range(policy_steps if with_action else tick_count):
        first_tick = len(physics_steps) + 1
        obs, *_ = env.step(torch.zeros(1) if with_action else None)
        if with_action:
            for tick in range(first_tick, len(physics_steps) + 1):
                if physics_steps[tick - 1]:
                    expected_reads.extend((name, tick, index) for name in ("action", "observation", "reward"))
                    expected_overlays.append(
                        StepContext(
                            actions=[("action", [float(tick), float(index)])],
                            observations=[("observation", [float(tick), float(index)])],
                            rewards=[("reward", [float(tick), float(index)])],
                            info=keybind_info,
                        )
                    )
        elif physics_steps[-1]:
            expected_overlays.append(StepContext(info=keybind_info))
        if with_action and index == 0:
            cached_obs = obs
            idle_obs, reward, terminated, truncated, info = env.step(None)
            assert idle_obs is cached_obs
            assert (reward, terminated, truncated) == (0.0, False, False)
            assert info["action_source"] == "none"
            assert info["keybind_info"] == keybind_info
            assert info["extras"] == {
                "episode_length": 1,
                "total_step_count": 1,
                "sim_step_count": decimation + 1,
                "terminated": False,
                "truncated": False,
                "Episode_Termination/teleoperation": 0,
            }
            if physics_steps[-1]:
                expected_overlays.append(StepContext(info=keybind_info))

    assert scene_updates == expected_overlays
    assert term_reads == expected_reads
    assert physics_steps == [render_interval > 0 and tick % render_interval == 0 for tick in range(1, tick_count + 1)]
    assert env._sim_step_count == tick_count
    assert env.step_count == env.total_step_count == policy_steps
    assert len(scene_updates) == sum(physics_steps)
    assert sensor.data == 1 + tick_count // 5
    if with_action:
        policy_calls = ["process"] + ["apply", "step"] * decimation + ["observe"]
        assert calls == policy_calls + ["step"] + policy_calls
        assert obs["policy"] == sensor.data
    else:
        assert calls == ["step"] * tick_count
        assert obs is env._last_obs


@pytest.mark.parametrize("depth_first", [False, True], ids=["color-first", "depth-first"])
def test_camera_observations_share_sampled_outputs(sim_ctx, monkeypatch, depth_first):
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import camera_depth, camera_rgb

    names = ("color_output", "depth_output")
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=names, update_period=0.1))
        cleanup.callback(sensor.close)
        env = cast(
            ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(assets={}, sensors={"camera": sensor}), device="cpu")
        )
        entity = SceneEntityCfg(name="camera")
        pixels = np.tile(np.array([0, 127, 255], dtype=np.uint8), (32, 64, 1))
        frames = {"color_output": pixels, "depth_output": np.full((32, 64, 1), 1.5, dtype=np.float32)}
        reads = []

        def read(output_name):
            reads.append(output_name)
            return memoryview(frames[output_name])

        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", read)
        observations = {"color_output": camera_rgb, "depth_output": camera_depth}
        order = names[::-1] if depth_first else names
        expected_rgb = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 255
        for dt in (0.0, 0.08):
            sensor.update(dt)
            images = {name: observations[name](env, entity, name) for name in order}
            torch.testing.assert_close(images["color_output"], expected_rgb)
            torch.testing.assert_close(images["depth_output"], torch.full((1, 1, 32, 64), 1.5))
            assert sorted(reads) == sorted(names)
            pixels.fill(255)
            frames["depth_output"] = np.empty(0, dtype=np.float32)

        # Only RGB is fresh at the next sampling boundary.
        sensor.update(0.02)
        torch.testing.assert_close(camera_rgb(env, entity, "color_output"), torch.ones_like(expected_rgb))
        assert sensor.data["depth_output"] is None
        torch.testing.assert_close(camera_depth(env, entity, "depth_output"), torch.zeros((1, 1, 32, 64)))
        assert sorted(reads) == sorted(names * 2)


def test_wara_overhead_camera_samples_every_observation_and_holds_frames(sim_ctx, monkeypatch):
    from agxcave.agxtasks.WARA.config.wara_task_cfg import WaraBasicEnvCfg

    env_cfg = WaraBasicEnvCfg()
    cfg = env_cfg.scene.fixed_camera_above
    assert cfg.update_period == pytest.approx(env_cfg.sim.dt * env_cfg.decimation)
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(cfg)
        cleanup.callback(sensor.close)
        reads = 0

        def read(output_name: str) -> memoryview:
            nonlocal reads
            assert output_name == "color_output"
            reads += 1
            # A new frame arrives every fifth observation at 10 FPS.
            if reads in (1, 6):
                return memoryview(np.full((258, 309, 3), reads, dtype=np.uint8))
            return memoryview(b"")

        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", read)
        for index, value in enumerate((1, 1, 1, 1, 1, 6), start=1):
            for _ in range(env_cfg.decimation):
                sensor.update(env_cfg.sim.dt)
            np.testing.assert_array_equal(sensor.data["color_output"], value)
            assert reads == index

        sensor.reset()
        assert sensor.data["color_output"] is None


def test_wara_wrist_observation_holds_reset_frame_until_next_render(sim_ctx, monkeypatch):
    from agxcave.agxtasks.WARA.config.wara_task_cfg import VisualObservationsCfg, WaraBasicEnvCfg

    cfg = WaraBasicEnvCfg()
    assert isinstance(cfg.observations, VisualObservationsCfg)
    term = cfg.observations.images.wrist_camera
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(cfg.scene.wrist_mounted_camera.replace(anchor=SensorAnchorCfg()))
        cleanup.callback(sensor.close)
        env = cast(
            ManagerBasedEnv,
            SimpleNamespace(scene=SimpleNamespace(sensors={"wrist_mounted_camera": sensor}), device="cpu"),
        )
        output = CameraOutput("color_output", None)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.consume)
        monkeypatch.setattr(agxRender, "getRuntimeFoundationStatus", lambda: SimpleNamespace(renderContextReady=True))

        def render():
            output.image = np.full((288, 512, 3), 64, dtype=np.uint8)

        sensor.reset()
        sensor.prepare_initial_observation(render)
        expected = torch.full((1, 3, 288, 512), 64 / 255)
        torch.testing.assert_close(term.func(env, **term.params), expected)

        for _ in range(cfg.decimation):
            sensor.update(cfg.sim.dt)
        torch.testing.assert_close(term.func(env, **term.params), expected)

        output.image = np.full((288, 512, 3), 128, dtype=np.uint8)
        for _ in range(cfg.decimation):
            sensor.update(cfg.sim.dt)
        torch.testing.assert_close(term.func(env, **term.params), expected * 2)
