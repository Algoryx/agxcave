from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import (
    CommandManager,
    CostManager,
    CurriculumManager,
    RewardManager,
    TeleoperationManager,
    TerminationManager,
)
from agxcave.agxenvs.sensors import CameraSensor, CameraSensorCfg, Lidar, LidarCfg, Sensor, SensorCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg, SceneDecoratorCfg
from agxcave.agxenvs.scene.scene_decorator import StepContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass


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


def test_lidar_holds_owned_sample_and_handles_empty_returns_and_reset(monkeypatch):
    import importlib

    lidar_module = importlib.import_module("agxcave.agxenvs.sensors.lidar")
    points = np.ones((2, 4), dtype=np.float32)
    view = SimpleNamespace(size=lambda: len(points), begin=lambda: SimpleNamespace(ptr=lambda: 0))
    sensor = Lidar(LidarCfg(origin_type="world", render_pointcloud=False, update_period=0.1))
    monkeypatch.setattr(sensor, "_output", SimpleNamespace(view=lambda: view))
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
def test_camera_holds_owned_sample_until_due_and_discards_it_on_reset(monkeypatch, depth, trailing_channel):
    sensor = CameraSensor(CameraSensorCfg(width=2, height=2, depth_camera=depth, update_period=0.1))
    shape, dtype = ((2, 2), np.float32) if depth else ((2, 2, 3), np.uint8)
    image = np.ones(shape, dtype=dtype)
    camera = SimpleNamespace(image=image[..., None] if trailing_channel else image)
    monkeypatch.setattr(sensor, "camera", camera, raising=False)
    sensor._camera_initialized = True
    monkeypatch.setattr(sensor, "_ensure_camera_created", lambda: None)

    np.testing.assert_array_equal(sensor.data, image)
    image.fill(2)
    sensor.update(0.08)
    np.testing.assert_array_equal(sensor.data, np.ones(shape, dtype=dtype))
    sensor.update(0.02)
    np.testing.assert_array_equal(sensor.data, image)

    image.fill(3)
    sensor.reset()
    np.testing.assert_array_equal(sensor.data, image)
    camera.image = None
    sensor.reset()
    assert sensor.data.shape == shape
    assert sensor.data.dtype == dtype
    assert not sensor.data.any()


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("has_image", [False, True])
def test_camera_observations_preserve_configured_shape_and_validate_mode(monkeypatch, depth, has_image):
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import camera_depth, camera_rgb

    sensor = CameraSensor(CameraSensorCfg(width=5, height=3, depth_camera=depth))
    shape = (3, 5, 1) if depth else (3, 5, 3)
    dtype = np.float32 if depth else np.uint8
    monkeypatch.setattr(
        sensor, "camera", SimpleNamespace(image=np.full(shape, 128, dtype=dtype) if has_image else None), raising=False
    )
    sensor._camera_initialized = True
    monkeypatch.setattr(sensor, "_ensure_camera_created", lambda: None)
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
        sensors={"sensor": sensor},
        scene_decorator=None,
        reset=sensor.reset,
        reset_sensors=sensor.reset,
        post_reset_relaxation=relax,
    )
    reset_env.event_manager = SimpleNamespace(apply=setup, reset=lambda: {})
    reset_env.observation_manager = SimpleNamespace(
        reset=reset_observations,
    )
    obs, _ = reset_env.reset()
    assert manager_baselines == [2]
    assert obs["policy"] == 2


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

    def step_simulation(*, render):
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
