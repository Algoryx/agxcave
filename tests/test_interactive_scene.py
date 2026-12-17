from types import SimpleNamespace
from typing import Any, cast
import logging

import pytest
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg
from agxcave.agxenvs.scene import Frame, FrameCfg, InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.scene.scene_decorator import SceneDecorator
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.relaxation import ResetRelaxationStatus
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets import ArticulationCfg, BoxRigidBody, BoxRigidBodyCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterial
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
)
from agxcave.agxenvs.sensors import Sensor, SensorCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.terrains import RigidTerrain, RigidTerrainCfg

try:
    import agx
    import agxSDK
    import agxSensor
except Exception as exc:
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_interactive_scene.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc


class _RecordingSimCtx:
    """Minimal SimulationContext stand-in: forwards step() to a fake sim."""

    def __init__(self, sim):
        self.sim = sim
        self.app = None
        self.root = None
        self.render_calls: list[tuple[bool, Viewer | None]] = []

    def step(self, render: bool, *, viewer: Viewer | None = None):
        self.render_calls.append((render, viewer))
        self.sim.stepForward()

    def reset_sim_and_capture_time(self) -> None:
        self.sim.setTimeStamp(0.0)


class _ResetTestSim:
    timestamp = 0.0

    def getTimeStamp(self):
        return self.timestamp

    def setTimeStamp(self, timestamp: float):
        self.timestamp = timestamp

    def stepForward(self):
        pass


def test_uniform_gravity_scene(
    simulation: agxSDK.Simulation,
    sim_ctx,
):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        gravity = UniformGravityFieldCfg(z=-1.62)

    with CleanupStack() as cleanup:
        scene = InteractiveScene(cfg=SceneCfg(), sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        gravity = simulation.getUniformGravity()
        assert agx.equivalent(agx.Vec3(0, 0, -1.62), gravity), "Uniform gravity not set correctly"


@pytest.mark.parametrize("nested", [False, True], ids=["missing-entity", "missing-entity-setting"])
def test_interactive_scene_rejects_missing_config_before_construction(sim_ctx, nested):
    class MustNotConstructDecorator(SceneDecorator):
        def __init__(self, cfg):
            raise AssertionError("Scene construction must follow config validation")

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(class_type=MustNotConstructDecorator)
        box: BoxRigidBodyCfg = MISSING

    cfg = SceneCfg()
    if nested:
        cfg.box = BoxRigidBodyCfg(class_type=MISSING)
    missing_field = "box.class_type" if nested else "box"

    with pytest.raises(TypeError, match=rf"(?s)Missing values detected.*{missing_field}"):
        InteractiveScene(cfg, sim_ctx)


def test_interactive_scene_allows_none_to_disable_inherited_entity(sim_ctx):
    @configclass
    class BaseSceneCfg(InteractiveSceneCfg):
        box: BoxRigidBodyCfg | None = BoxRigidBodyCfg()

    @configclass
    class SceneCfg(BaseSceneCfg):
        box: BoxRigidBodyCfg | None = None

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        assert scene.assets == {}
        assert scene.rigid_bodies == {}


def test_interactive_scene_rejects_unsupported_entry(sim_ctx):
    class MustNotConstructBody(BoxRigidBody):
        def __init__(self, cfg):
            raise AssertionError("Scene entries must be validated before asset construction")

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        box: BoxRigidBodyCfg = BoxRigidBodyCfg(class_type=MustNotConstructBody)
        unsupported: str = "not an entity config"

    with pytest.raises(TypeError, match="Unsupported scene entry 'unsupported': str"):
        InteractiveScene(SceneCfg(), sim_ctx)


@pytest.mark.parametrize("position", [None, (1.0, 2.0, 3.0)])
def test_interactive_scene_accepts_optional_frame(sim_ctx, position):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target: FrameCfg | None = None if position is None else FrameCfg(pos=position)

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        if position is None:
            assert scene.frames == {}
        else:
            assert isinstance(scene.frames["target"], Frame)
            assert tuple(scene.frames["target"].get_position()) == pytest.approx(position)


def test_interactive_scene_defers_sensor_construction(sim_ctx):
    calls: list[str] = []
    scene = InteractiveScene.__new__(InteractiveScene)

    class RecordingSensor(Sensor):
        def _initialize_impl(self):
            assert "box" in scene.rigid_bodies
            calls.append("sensor")

        def _update_buffers_impl(self):
            pass

        @property
        def data(self):
            return None

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        # Deliberately precedes the asset it depends on.
        scanner: SensorCfg = SensorCfg(class_type=RecordingSensor)
        box: BoxRigidBodyCfg = BoxRigidBodyCfg()

    with CleanupStack() as cleanup:
        scene.__init__(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        assert calls == ["sensor"]
        assert isinstance(scene.sensors["scanner"], RecordingSensor)
        assert not hasattr(scene, "_sensor_cfgs")
        assert not hasattr(scene, "_contact_material_cfgs")


@pytest.mark.parametrize("render_interval", [0, 1, 4])
@pytest.mark.parametrize("viewer_enabled", [False, True])
def test_interactive_scene_builds_configured_frame_before_sensors(
    sim_ctx, monkeypatch, render_interval, viewer_enabled
):
    calls: list[str] = []
    monkeypatch.setattr(sim_ctx, "_render_interval", render_interval)

    class RecordingViewer(Viewer):
        def __init__(self, cfg):
            assert "scanner" in scene.sensors
            assert "box" in scene.rigid_bodies
            self.cfg = cfg
            calls.append("viewer")

        def close(self):
            pass

    class RecordingDecorator(SceneDecorator):
        def __init__(self, cfg):
            calls.append("decorator")
            super().__init__(cfg)

    class RecordingBody(BoxRigidBody):
        def __init__(self, cfg):
            calls.append("entities")
            super().__init__(cfg)

    class RecordingContact(ContactMaterial):
        def __init__(self, cfg, scene):
            calls.append("contact_materials")
            super().__init__(cfg, scene)

    class RecordingSensor(Sensor):
        def _initialize_impl(self):
            assert isinstance(scene.frames["target"], Frame)
            assert "box" in scene.rigid_bodies
            assert "contact" in scene.contact_materials
            calls.append("sensor")

        def _update_buffers_impl(self):
            pass

        @property
        def data(self):
            return None

    class RecordingFrame(Frame):
        def __init__(self, cfg):
            calls.append("frame")
            super().__init__(cfg)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer: ViewerCfg | None = ViewerCfg(class_type=RecordingViewer)
        scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(class_type=RecordingDecorator)
        # Sensors must follow contact-material construction regardless of field order.
        scanner: SensorCfg = SensorCfg(class_type=RecordingSensor)
        contact: ContactMaterialCfg = ContactMaterialCfg(
            class_type=RecordingContact,
            entity1=AssetMaterialRef(asset_name="box", material_name="BoxMaterial"),
            entity2=AssetMaterialRef(asset_name="box", material_name="BoxMaterial"),
            parameters=ContactMaterialParametersCfg(restitution=0.25),
        )
        box: BoxRigidBodyCfg = BoxRigidBodyCfg(class_type=RecordingBody)
        target: FrameCfg = FrameCfg(class_type=RecordingFrame, pos=(1.0, 2.0, 3.0))

    scene = InteractiveScene.__new__(InteractiveScene)
    cfg = SceneCfg()
    if not viewer_enabled:
        cfg.viewer = None
    with CleanupStack() as cleanup:
        scene.__init__(cfg, sim_ctx)
        cleanup.callback(scene.close)
        expected = ["decorator", "entities", "frame", "contact_materials", "sensor"]
        if render_interval > 0 and viewer_enabled:
            expected.append("viewer")
            assert isinstance(scene.viewer, RecordingViewer)
            assert scene.viewer.cfg is scene.cfg.viewer
        else:
            assert scene.viewer is None
        assert calls == expected
        with pytest.raises(AttributeError):
            setattr(scene, "viewer", None)


def test_interactive_scene_reset_orders_assets_frames_and_sensors():
    reset_calls: list[str] = []

    class Resettable:
        def __init__(self, name):
            self.name = name

        def reset(self):
            reset_calls.append(self.name)

    class ResettableSensor:
        def reset(self):
            reset_calls.append("sensor")

    scene = InteractiveScene.__new__(InteractiveScene)
    scene._terrain = None
    scene._assets = {"asset": cast(AssetBase, Resettable("asset"))}
    scene._sensors = {"sensor": cast(Sensor, ResettableSensor())}
    frame = Resettable("frame")
    scene._frames = {"frame": cast(Frame, frame)}

    scene.reset()

    assert reset_calls == ["asset", "frame", "sensor"]


@pytest.mark.parametrize("sensor_count", [0, 2])
def test_interactive_scene_sensor_lifecycle_preserves_lazy_sampling(sim_ctx, sensor_count):
    class CountingSensor(Sensor):
        def _initialize_impl(self):
            self.samples = 0

        def _update_buffers_impl(self):
            self.samples += 1

        @property
        def data(self):
            self._update_outdated_buffers()
            return self.samples

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        first: SensorCfg | None = SensorCfg(class_type=CountingSensor, update_period=0.1) if sensor_count else None
        second: SensorCfg | None = SensorCfg(class_type=CountingSensor, update_period=0.2) if sensor_count else None

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        assert len(scene.sensors) == sensor_count
        sensors = list(scene.sensors.values())

        def advance_sensor_clocks(dt: float) -> None:
            for sensor in sensors:
                sensor.update(dt)

        assert [sensor.data for sensor in sensors] == [1] * sensor_count
        advance_sensor_clocks(0.1)
        assert [sensor.data for sensor in sensors] == ([2, 1] if sensor_count else [])
        advance_sensor_clocks(0.1)
        assert [sensor.data for sensor in sensors] == ([3, 2] if sensor_count else [])
        advance_sensor_clocks(0.05)
        scene.reset()
        before = [sensor.data for sensor in sensors]
        assert before == ([4, 3] if sensor_count else [])
        advance_sensor_clocks(0.05)
        assert [sensor.data for sensor in sensors] == before


def test_interactive_scene_rejects_second_terrain(sim_ctx):
    class MustNotConstructTerrain(RigidTerrain):
        def __init__(self, cfg):
            raise AssertionError("A second terrain must be rejected before construction")

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground: RigidTerrainCfg = RigidTerrainCfg(num_elements_x=3, num_elements_y=3)

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        first_terrain = scene.terrain
        assert isinstance(first_terrain, RigidTerrain)

        with pytest.raises(ValueError, match="Cannot add terrain 'second': the scene already has a terrain"):
            scene._add_entity(RigidTerrainCfg(class_type=MustNotConstructTerrain), "second", cleanup=cleanup)

        assert scene.terrain is first_terrain


@pytest.mark.parametrize("failure", [None, "viewer", "sensor", "frame", "asset_1", "asset_2", "terrain", "decorator"])
def test_interactive_scene_close_continues_close_callchain(sim_ctx, monkeypatch, failure):
    calls: list[str] = []

    def record_cleanup(name: str) -> None:
        calls.append(name)
        if name == failure:
            raise RuntimeError(f"{name} cleanup failed")

    class RecordingViewer(Viewer):
        def __init__(self, cfg):
            self.cfg = cfg

        def close(self):
            record_cleanup("viewer")

    class RecordingSensor(Sensor):
        def _initialize_impl(self):
            pass

        def _update_buffers_impl(self):
            pass

        @property
        def data(self):
            return None

        def close(self):
            record_cleanup("sensor")

    class RecordingFrame(Frame):
        def set_debug_vis(self, enabled):
            super().set_debug_vis(enabled)
            if not enabled:
                record_cleanup("frame")

    class RecordingBody(BoxRigidBody):
        def close(self):
            super().close()
            record_cleanup(self.body.getName())

    class RecordingTerrain(RigidTerrain):
        def close(self):
            super().close()
            record_cleanup("terrain")

    class RecordingDecorator(SceneDecorator):
        def close(self):
            super().close()
            record_cleanup("decorator")

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer: ViewerCfg = ViewerCfg(class_type=RecordingViewer)
        scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(class_type=RecordingDecorator)
        first: BoxRigidBodyCfg = BoxRigidBodyCfg(class_type=RecordingBody, name="asset_1")
        marker: FrameCfg = FrameCfg(class_type=RecordingFrame, debug_vis=True)
        terrain: RigidTerrainCfg = RigidTerrainCfg(class_type=RecordingTerrain, num_elements_x=3, num_elements_y=3)
        second: BoxRigidBodyCfg = BoxRigidBodyCfg(class_type=RecordingBody, name="asset_2")
        sensor: SensorCfg = SensorCfg(class_type=RecordingSensor)

    monkeypatch.setattr(sim_ctx, "_render_interval", 1)
    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        assert calls == []

        if failure is None:
            scene.close()
        else:
            with pytest.raises(RuntimeError, match=f"{failure} cleanup failed"):
                scene.close()

        scene.close()
        assert calls == ["viewer", "sensor", "asset_2", "terrain", "frame", "asset_1", "decorator"]


@pytest.mark.parametrize("stage", ["asset", "sensor", "viewer"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_scene_construction_closes_completed_entities(sim_ctx, monkeypatch, stage, cleanup_fails):
    calls: list[str] = []

    class RecordingDecorator(SceneDecorator):
        def close(self):
            super().close()
            calls.append("decorator.close")

    class RecordingBody(BoxRigidBody):
        def close(self):
            calls.append("asset.close")
            super().close()
            if cleanup_fails:
                raise ValueError("asset cleanup failed")

    class FailedBody(BoxRigidBody):
        def __init__(self, cfg):
            raise RuntimeError("asset initialization failed")

    class RecordingSensor(Sensor):
        def _initialize_impl(self):
            pass

        def _update_buffers_impl(self):
            pass

        @property
        def data(self):
            return None

        def close(self):
            calls.append("sensor.close")
            super().close()

    class FailedSensor(RecordingSensor):
        def _initialize_impl(self):
            raise RuntimeError("sensor initialization failed")

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        scene_decorator: SceneDecoratorCfg = SceneDecoratorCfg(class_type=RecordingDecorator)
        box: BoxRigidBodyCfg = BoxRigidBodyCfg(class_type=RecordingBody)
        broken_box: BoxRigidBodyCfg | None = BoxRigidBodyCfg(class_type=FailedBody) if stage == "asset" else None
        sensor: SensorCfg = SensorCfg(class_type=RecordingSensor)
        broken_sensor: SensorCfg | None = SensorCfg(class_type=FailedSensor) if stage == "sensor" else None

    def fail_viewer(scene):
        raise RuntimeError("viewer initialization failed")

    monkeypatch.setattr(InteractiveScene, "close", lambda scene: pytest.fail("Constructor must unwind its own stack"))
    if stage == "viewer":
        monkeypatch.setattr(InteractiveScene, "_create_viewer", fail_viewer)

    error_type = ValueError if cleanup_fails else RuntimeError
    message = "asset cleanup failed" if cleanup_fails else f"{stage} initialization failed"
    with pytest.raises(error_type, match=message) as error:
        InteractiveScene(SceneCfg(), sim_ctx)

    expected = ["asset.close"] if stage == "asset" else ["sensor.close", "asset.close"]
    assert calls == [*expected, "decorator.close"]
    if cleanup_fails:
        assert isinstance(error.value.__context__, RuntimeError)
        assert str(error.value.__context__) == f"{stage} initialization failed"
    # A scene never closes the caller's context, including during rollback.
    sim_ctx.step()


@pytest.mark.parametrize(
    "robot_cfg",
    [pytest.param(FRANKA_PANDA_CFG, id="franka"), pytest.param(KOMATSU_FORWARDER_CFG, id="forwarder")],
)
@pytest.mark.parametrize("rollback", [False, True], ids=["close", "rollback"])
def test_standalone_scene_unregisters_articulation_listeners(
    sim_ctx: SimulationContext, monkeypatch: pytest.MonkeyPatch, robot_cfg: ArticulationCfg, rollback: bool
):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot: ArticulationCfg = robot_cfg.copy()

    sim = sim_ctx.sim
    borrowed_context = SimulationContext.create_from_agx_env(sim, render_interval=0)
    listener_ids: list[agx.Uuid] = []

    def create_viewer(scene: InteractiveScene) -> None:
        robot = scene.articulations["robot"]
        listener_ids.extend((robot.joint_interface.getUuid(), robot.joint_interface.signals.getUuid()))
        if isinstance(robot, Forwarder895):
            listener_ids.append(robot.engine_control.getUuid())
        assert all(sim.getEventListener(listener_id) is not None for listener_id in listener_ids)
        if rollback:
            raise RuntimeError("viewer initialization failed")

    monkeypatch.setattr(InteractiveScene, "_create_viewer", create_viewer)
    with CleanupStack() as cleanup:
        if rollback:
            with pytest.raises(RuntimeError, match="^viewer initialization failed$"):
                scene = InteractiveScene(SceneCfg(), borrowed_context)
                cleanup.callback(scene.close)
        else:
            scene = InteractiveScene(SceneCfg(), borrowed_context)
            cleanup.callback(scene.close)

    assert listener_ids
    remaining = [listener_id for listener_id in listener_ids if sim.getEventListener(listener_id) is not None]
    assert remaining == []
    start_time = sim.getTimeStamp()
    sim_ctx.step()
    assert sim.getTimeStamp() == pytest.approx(start_time + sim_ctx.dt)


def test_interactive_scene_post_reset_relaxation_steps_until_stable():
    calls: list[str] = []

    class Sim(_ResetTestSim):
        def stepForward(self):
            calls.append("step")

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def __init__(self):
            self._statuses = iter((False, True, True))

        def prepare_reset_relaxation(self):
            calls.append("prepare")

        def reset_relaxation_status(self):
            is_relaxed = next(self._statuses)
            calls.append(f"status:{is_relaxed}")
            return ResetRelaxationStatus(relaxed=is_relaxed, name="asset")

        def finalize_reset_relaxation(self):
            calls.append("finalize")

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5, stable_steps=2))
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    result = scene.post_reset_relaxation()

    assert result.steps == 3
    assert result.stable is True
    assert calls == [
        "prepare",
        "step",
        "status:False",
        "step",
        "status:True",
        "step",
        "status:True",
        "finalize",
    ]


@pytest.mark.parametrize("render", [False, True])
def test_interactive_scene_post_reset_relaxation_forwards_render_flag_and_viewer(render: bool):
    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def prepare_reset_relaxation(self):
            return None

        def reset_relaxation_status(self):
            return ResetRelaxationStatus(relaxed=True, name="asset")

        def finalize_reset_relaxation(self):
            return None

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(
        reset_relaxation=ResetRelaxationCfg(max_steps=5, stable_steps=1, render_relaxation=render)
    )
    sim = _ResetTestSim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = object()
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    scene.post_reset_relaxation()

    assert scene._sim_ctx.render_calls == [(render, scene._viewer)]


def test_that_scene_post_reset_relaxation_resets_simulation_timestamp():
    shifts: list[float] = []

    class Sim(_ResetTestSim):
        def __init__(self):
            self.timestamp = 42.0
            self.step_timestamps: list[float] = []

        def stepForward(self):
            self.step_timestamps.append(self.timestamp)
            self.timestamp += 0.1

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def on_simulation_time_changed(self, time_shift: float):
            shifts.append(time_shift)

        def prepare_reset_relaxation(self):
            return None

        def reset_relaxation_status(self):
            return ResetRelaxationStatus(relaxed=True, name="asset")

        def finalize_reset_relaxation(self):
            return None

    sim = Sim()
    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5, stable_steps=2))
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    result = scene.post_reset_relaxation()

    assert result.steps == 2
    assert sim.step_timestamps == [0.0, 0.1]
    assert sim.timestamp == 0.0
    assert shifts == pytest.approx([-42.0, -0.2])


def test_interactive_scene_post_reset_relaxation_resets_timestamp_when_disabled():
    sim = _ResetTestSim()
    sim.setTimeStamp(42.0)
    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(enabled=False))
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {}
    scene._sensors = {}

    result = scene.post_reset_relaxation()

    assert result.reason == "disabled"
    assert sim.timestamp == 0.0


def test_interactive_scene_post_reset_relaxation_skips_disabled_asset_with_lifecycle_hooks():
    calls: list[str] = []
    shifts: list[float] = []

    class Sim(_ResetTestSim):
        def stepForward(self):
            calls.append("step")

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg(enabled=False))

        def on_simulation_time_changed(self, time_shift: float):
            shifts.append(time_shift)

        def prepare_reset_relaxation(self):
            calls.append("prepare")

        def finalize_reset_relaxation(self):
            calls.append("finalize")

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5))
    sim = Sim()
    sim.setTimeStamp(42.0)
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    result = scene.post_reset_relaxation()

    assert result.reason == "no_participants"
    assert result.steps == 0
    assert calls == []
    assert shifts == [-42.0]


def test_interactive_scene_post_reset_relaxation_raises_when_status_not_implemented():
    class ConcreteAsset(AssetBase):
        def _initialize_impl(self):
            pass

        def _create_visual(self):
            pass

        def add_to_sensor_environment(self, environment: agxSensor.Environment) -> None:
            pass

        def get_material(self, name: str):
            raise NotImplementedError

        def reset(self):
            pass

    asset: Any = ConcreteAsset.__new__(ConcreteAsset)
    asset.cfg = SimpleNamespace(relaxation=RelaxationCfg())

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5))
    sim = _ResetTestSim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": asset}
    scene._sensors = {}

    with pytest.raises(
        NotImplementedError,
        match="ConcreteAsset must implement reset_relaxation_status when participating in reset relaxation.",
    ):
        scene.post_reset_relaxation()


def test_interactive_scene_post_reset_relaxation_logs_at_configured_interval(caplog):
    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def __init__(self):
            self._count = 0

        def prepare_reset_relaxation(self):
            return None

        def reset_relaxation_status(self):
            self._count += 1
            return ResetRelaxationStatus(
                relaxed=self._count >= 2,
                name="asset",
                metrics={"body.linear_velocity": float(self._count)},
            )

        def finalize_reset_relaxation(self):
            return None

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=3, stable_steps=1, log_every_n_steps=3))
    sim = _ResetTestSim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    with caplog.at_level(logging.INFO, logger="agxcave.agxenvs.relaxation"):
        result = scene.post_reset_relaxation()

    assert result.steps == 2
    assert "reset relaxation step=2 scene_stable=True asset=asset relaxed=True" in caplog.text
    assert "body.linear_velocity" in caplog.text
    assert "step=1" not in caplog.text


def test_interactive_scene_post_reset_relaxation_finalizes_when_stepping_fails():
    calls: list[str] = []
    shifts: list[float] = []

    class Sim(_ResetTestSim):
        def stepForward(self):
            calls.append("step")
            self.timestamp += 0.1
            raise RuntimeError("step failed")

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def on_simulation_time_changed(self, time_shift: float):
            shifts.append(time_shift)

        def prepare_reset_relaxation(self):
            calls.append("prepare")

        def reset_relaxation_status(self):
            return ResetRelaxationStatus(relaxed=False, name="asset")

        def finalize_reset_relaxation(self):
            calls.append("finalize")

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5))
    sim = Sim()
    sim.setTimeStamp(42.0)
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    with pytest.raises(RuntimeError, match="step failed"):
        scene.post_reset_relaxation()

    assert calls == ["prepare", "step", "finalize"]
    assert sim.timestamp == 0.0
    assert shifts == pytest.approx([-42.0, -0.1])


def test_interactive_scene_post_reset_relaxation_fails_unstable_required_asset():
    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def prepare_reset_relaxation(self):
            return None

        def reset_relaxation_status(self):
            return ResetRelaxationStatus(
                relaxed=False,
                name="asset",
                reason="still moving",
                metrics={"body.linear_velocity": 1.0},
            )

        def finalize_reset_relaxation(self):
            return None

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=2))
    sim = _ResetTestSim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene._viewer = None
    scene._terrain = None
    scene._assets = {"asset": Asset()}
    scene._sensors = {}

    with pytest.raises(RuntimeError, match="asset.*still moving.*body.linear_velocity=1"):
        scene.post_reset_relaxation()


# TODO: Add the PointGravityField when it is possible to cast GravityField to PointGravityField in python.
# This requires updated AGX version with swig bindings for `.asPointGravityField()`
# def test_point_gravity_scene(simulation: agxSDK.Simulation, application: agxOSG.ExampleApplication):
#     @configclass
#     class SceneCfg(InteractiveSceneCfg):
#         gravity = PointGravityFieldCfg(x=0, y=0, z=0, magnitude=1.62)

#     scene = InteractiveScene(cfg = SceneCfg(), sim=simulation, app=application, root=application.getSceneRoot())
#     scene._build_scene()
#     gravity_field = simulation.getGravityField().asPointGravityField()
#     assert agx.equivalent(agx.Vec3(0, 0, 0), gravity_field.getCenter()), "Center of point gravity field is not set correctly"
#     assert agx.equivalent(1.62, gravity_field.getGravity()), "Magnitude is not set correctly"
