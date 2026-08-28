from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
import logging

import pytest
import torch
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg, RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.relaxation import ResetRelaxationStatus
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.control.joint_interface import JointInterface
from agxcave.agxenvs.control.signals import Signals
from agxcave.agxenvs.sensors import Sensor, SensorCfg

try:
    import agx
    import agxSDK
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
        self.render_calls: list[bool] = []

    def step(self, render: bool):
        self.render_calls.append(render)
        self.sim.stepForward()


def test_uniform_gravity_scene(
    simulation: agxSDK.Simulation,
    sim_ctx,
):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        gravity = UniformGravityFieldCfg(z=-1.62)

    scene = InteractiveScene(cfg=SceneCfg(), sim_ctx=sim_ctx)
    try:
        gravity = simulation.getUniformGravity()
        assert agx.equivalent(agx.Vec3(0, 0, -1.62), gravity), "Uniform gravity not set correctly"
    finally:
        scene.close()


def test_interactive_scene_defers_sensor_construction():
    calls: list[str] = []

    class RecordingSensor(Sensor):
        def _initialize_impl(self):
            calls.append("sensor")

        @property
        def data(self):
            return None

    @dataclass
    class SceneCfg:
        scanner: SensorCfg

    scene = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SceneCfg(scanner=SensorCfg(class_type=RecordingSensor))
    scene.assets = {}
    scene.sensors = {}
    scene._sensor_cfgs = {}
    scene.contact_material_cfgs = {}
    scene.terrain = None

    scene._add_entities_from_cfg()

    assert calls == []
    assert scene.sensors == {}
    assert list(scene._sensor_cfgs) == ["scanner"]

    scene._add_sensors_from_cfg()

    assert calls == ["sensor"]
    assert isinstance(scene.sensors["scanner"], RecordingSensor)


def test_interactive_scene_builds_target_frame_before_sensors(monkeypatch):
    calls: list[str] = []

    class RecordingSensor:
        def __init__(self, _cfg):
            calls.append("sensor")

    scene = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(scene_decorator=None, target_position=(1.0, 2.0, 3.0))
    scene.sensors = {}
    scene._sensor_cfgs = {"sensor": SimpleNamespace(class_type=RecordingSensor)}
    scene._add_entities_from_cfg = lambda: calls.append("entities")
    scene._handle_contact_materials = lambda: calls.append("contact_materials")
    scene._create_target_frame_if_configured = lambda: calls.append("target_frame")
    monkeypatch.setattr(
        "agxcave.agxenvs.scene.interactive_scene.SceneDecorator",
        lambda _cfg: None,
    )

    scene._build_scene()

    assert calls == ["entities", "contact_materials", "target_frame", "sensor"]


def test_interactive_scene_reset_only_calls_asset_reset():
    reset_calls: list[str] = []

    class Resettable:
        def reset(self):
            reset_calls.append("asset")

    class ResettableSensor:
        def reset(self):
            reset_calls.append("sensor")

    scene = InteractiveScene.__new__(InteractiveScene)
    scene.terrain = None
    scene.assets = {"asset": Resettable()}
    scene.sensors = {"sensor": ResettableSensor()}

    scene.reset()

    assert reset_calls == ["asset", "sensor"]


def test_interactive_scene_close_closes_scene_owned_objects_before_clearing_references():
    calls: list[str] = []

    class Sim:
        def remove(self, obj):
            calls.append(f"sim.remove:{obj}")

    class Closable:
        def __init__(self, name: str):
            self.name = name

        def close(self):
            calls.append(f"{self.name}.close")

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene._closed = False
    scene._sim_ctx = SimpleNamespace(sim=Sim())
    scene.assets = {"asset": Closable("asset")}
    scene.sensors = {"sensor": Closable("sensor")}
    scene._sensor_cfgs = {"sensor": object()}
    scene.terrain = Closable("terrain")
    scene.contact_materials = {"contact": object()}
    scene.contact_material_cfgs = {"contact": object()}
    scene.target_frame = "target_frame"

    scene.close()

    assert calls == [
        "sensor.close",
        "asset.close",
        "terrain.close",
        "sim.remove:target_frame",
    ]
    assert scene.assets == {}
    assert scene.sensors == {}
    assert scene._sensor_cfgs == {}
    assert scene.contact_materials == {}
    assert scene.contact_material_cfgs == {}
    assert scene.terrain is None
    assert scene._sim_ctx is None
    assert scene.target_frame is None
    assert scene._closed is True


def test_manager_based_env_close_closes_scene_before_simulation_context():
    calls: list[str] = []

    class Scene:
        def close(self):
            calls.append("scene.close")

    class SimCtx:
        def close(self):
            calls.append("sim_ctx.close")

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._closed = False
    env.scene = Scene()
    env.viewer = None
    env._sim_ctx = SimCtx()
    env.sim = object()
    env.app = object()
    env.root = object()
    for attr in (
        "action_manager",
        "observation_manager",
        "reward_manager",
        "cost_manager",
        "command_manager",
        "curriculum_manager",
        "event_manager",
        "termination_manager",
        "teleoperation_manager",
    ):
        setattr(env, attr, object())

    ManagerBasedEnv.close(env)

    assert calls == ["scene.close", "sim_ctx.close"]
    assert env._closed is True
    with pytest.raises(AttributeError):
        env.scene
    with pytest.raises(AttributeError):
        env._sim_ctx


def test_articulation_close_closes_joint_interface_and_removes_agx_objects():
    calls: list[str] = []

    class Sim:
        def remove(self, obj):
            calls.append(f"sim.remove:{obj}")

    class _FakeJointInterface:
        def close(self):
            calls.append("joint_interface.close")

    articulation: Any = Articulation.__new__(Articulation)
    articulation._closed = False
    articulation.sim = Sim()
    articulation.joint_interface = _FakeJointInterface()
    articulation._merged_body = "merged_body"
    articulation._assembly = "assembly"
    articulation._bodies = [object()]
    articulation._constraints = [object()]
    articulation._body_transforms = [object()]
    articulation._materials = {"material": object()}
    articulation._kinematic_chains = {"chain": object()}
    articulation._openplx_result = object()
    articulation.ref_body = object()

    articulation.close()

    assert calls == [
        "joint_interface.close",
        "sim.remove:merged_body",
        "sim.remove:assembly",
    ]
    assert articulation._merged_body is None
    assert articulation._bodies == []
    assert articulation._constraints == []
    with pytest.raises(AttributeError):
        articulation._openplx_result
    with pytest.raises(AttributeError):
        articulation._assembly
    with pytest.raises(AttributeError):
        articulation.joint_interface
    with pytest.raises(AttributeError):
        articulation.ref_body
    assert articulation.sim is None


def test_joint_interface_close_unregisters_listeners_and_breaks_articulation_refs():
    calls: list[str] = []

    class Sim:
        def removeEventListener(self, listener):
            assert listener is interface
            calls.append("joint_interface.remove")

    class SignalInterface:
        def close(self):
            calls.append("signals.close")

    interface = SimpleNamespace(
        _closed=False,
        _sim=Sim(),
        signals=SignalInterface(),
        _controllers={"controller": object()},
        _joints={"joint": object()},
        _hinge_joints={"joint": object()},
        _prism_joints={"joint": object()},
        _actuated_joints={"joint": object()},
        _articulation=object(),
        _cfg=object(),
    )

    JointInterface.close(interface)

    assert calls == ["joint_interface.remove", "signals.close"]
    assert interface._closed is True
    with pytest.raises(AttributeError):
        interface.signals
    assert interface._controllers == {}
    assert interface._joints == {}
    with pytest.raises(AttributeError):
        interface._articulation
    with pytest.raises(AttributeError):
        interface._cfg
    with pytest.raises(AttributeError):
        interface._sim


def test_signals_close_unregisters_listener_and_drops_openplx_refs():
    calls: list[str] = []

    class Sim:
        def removeEventListener(self, listener):
            assert listener is signals
            calls.append("signals.remove")

    signals = SimpleNamespace(
        _closed=False,
        _sim=Sim(),
        _scene=object(),
        _inq=object(),
        _outq=object(),
        interface=object(),
        inputs={"input": object()},
        outputs={"output": object()},
        output_values={"output": 1.0},
    )

    Signals.close(signals)

    assert calls == ["signals.remove"]
    assert signals._closed is True
    assert signals._sim is None
    assert signals._scene is None
    assert signals._inq is None
    assert signals._outq is None
    assert signals.interface is None
    assert signals.inputs == {}
    assert signals.outputs == {}
    assert signals.output_values == {}


def test_interactive_scene_post_reset_relaxation_steps_until_stable():
    calls: list[str] = []

    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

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
    scene.assets = {"asset": Asset()}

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
def test_interactive_scene_post_reset_relaxation_forwards_render_flag(render: bool):
    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

        def stepForward(self):
            return None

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
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {"asset": Asset()}

    scene.post_reset_relaxation()

    assert scene._sim_ctx.render_calls == [render]


def test_that_scene_post_reset_relaxation_resets_simulation_timestamp():
    class Sim:
        def __init__(self):
            self.timestamp = 42.0
            self.step_timestamps: list[float] = []

        def getTimeStamp(self):
            return self.timestamp

        def setTimeStamp(self, timestamp: float):
            self.timestamp = timestamp

        def stepForward(self):
            self.step_timestamps.append(self.timestamp)
            self.timestamp += 0.1

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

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
    scene.assets = {"asset": Asset()}

    result = scene.post_reset_relaxation()

    assert result.steps == 2
    assert sim.step_timestamps == [0.0, 0.1]
    assert sim.timestamp == 0.0


def test_interactive_scene_post_reset_relaxation_resets_timestamp_when_disabled():
    class Sim:
        def __init__(self):
            self.timestamp = 42.0

        def setTimeStamp(self, timestamp: float):
            self.timestamp = timestamp

    sim = Sim()
    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(enabled=False))
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {}

    result = scene.post_reset_relaxation()

    assert result.reason == "disabled"
    assert sim.timestamp == 0.0


def test_interactive_scene_post_reset_relaxation_skips_disabled_asset_with_lifecycle_hooks():
    calls: list[str] = []

    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

        def stepForward(self):
            calls.append("step")

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg(enabled=False))

        def prepare_reset_relaxation(self):
            calls.append("prepare")

        def finalize_reset_relaxation(self):
            calls.append("finalize")

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5))
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {"asset": Asset()}

    result = scene.post_reset_relaxation()

    assert result.reason == "no_participants"
    assert result.steps == 0
    assert calls == []


def test_interactive_scene_post_reset_relaxation_raises_when_status_not_implemented():
    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

        def stepForward(self):
            return None

    class ConcreteAsset(AssetBase):
        def _initialize_impl(self):
            pass

        def _create_visual(self):
            pass

        def get_material(self, ref=None):  # type: ignore[override]
            pass

        def reset(self):
            pass

    asset: Any = ConcreteAsset.__new__(ConcreteAsset)
    asset.cfg = SimpleNamespace(relaxation=RelaxationCfg())

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5))
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {"asset": asset}

    with pytest.raises(
        NotImplementedError,
        match="ConcreteAsset must implement reset_relaxation_status when participating in reset relaxation.",
    ):
        scene.post_reset_relaxation()


def test_interactive_scene_post_reset_relaxation_logs_at_configured_interval(caplog):
    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

        def stepForward(self):
            return None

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
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {"asset": Asset()}

    with caplog.at_level(logging.INFO, logger="agxcave.agxenvs.relaxation"):
        result = scene.post_reset_relaxation()

    assert result.steps == 2
    assert "reset relaxation step=2 scene_stable=True asset=asset relaxed=True" in caplog.text
    assert "body.linear_velocity" in caplog.text
    assert "step=1" not in caplog.text


def test_interactive_scene_post_reset_relaxation_finalizes_when_stepping_fails():
    calls: list[str] = []

    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

        def stepForward(self):
            calls.append("step")
            raise RuntimeError("step failed")

    class Asset:
        cfg = SimpleNamespace(relaxation=RelaxationCfg())

        def prepare_reset_relaxation(self):
            calls.append("prepare")

        def reset_relaxation_status(self):
            return ResetRelaxationStatus(relaxed=False, name="asset")

        def finalize_reset_relaxation(self):
            calls.append("finalize")

    scene: Any = InteractiveScene.__new__(InteractiveScene)
    scene.cfg = SimpleNamespace(reset_relaxation=ResetRelaxationCfg(max_steps=5))
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {"asset": Asset()}

    with pytest.raises(RuntimeError, match="step failed"):
        scene.post_reset_relaxation()

    assert calls == ["prepare", "step", "finalize"]


def test_interactive_scene_post_reset_relaxation_fails_unstable_required_asset():
    class Sim:
        def setTimeStamp(self, _timestamp: float):
            return None

        def stepForward(self):
            return None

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
    sim = Sim()
    scene._sim_ctx = _RecordingSimCtx(sim)
    scene.assets = {"asset": Asset()}

    with pytest.raises(RuntimeError, match="asset.*still moving.*body.linear_velocity=1"):
        scene.post_reset_relaxation()


def test_manager_based_env_reset_relaxes_after_events_before_initial_compute():
    calls: list[str] = []

    class Scene:
        scene_decorator = None

        def reset(self):
            calls.append("scene.reset")

        def post_reset_relaxation(self):
            calls.append("scene.post_reset_relaxation")
            return SimpleNamespace(steps=2, stable=True)

    class Manager:
        def __init__(self, name: str):
            self.name = name

        def reset(self):
            calls.append(f"{self.name}.reset")
            return {}

    class Curriculum(Manager):
        def compute(self):
            calls.append("curriculum.compute")

    class Observation(Manager):
        def compute(self):
            calls.append("observation.compute")
            return {"policy": torch.zeros(1)}

    class ScalarCompute(Manager):
        def compute(self, dt: float):
            calls.append(f"{self.name}.compute:{dt}")
            return 0.0

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._sim_ctx = SimpleNamespace(device=torch.device("cpu"))
    env.scene = Scene()
    env.extras = {}
    env.command_manager = Manager("command")
    env.curriculum_manager = Curriculum("curriculum")
    env.action_manager = Manager("action")
    env.observation_manager = Observation("observation")
    env.reward_manager = ScalarCompute("reward")
    env.cost_manager = ScalarCompute("cost")
    env.event_manager = Manager("event")
    env.termination_manager = Manager("termination")
    env.teleoperation_manager = None

    obs, info = ManagerBasedEnv.reset(env)

    assert set(obs) == {"policy"}
    assert torch.equal(obs["policy"], torch.zeros(1))  # type: ignore[arg-type]
    assert info["extras"]["log"]["ResetRelaxation/steps"] == 2  # type: ignore[index]
    assert calls == [
        "scene.reset",
        "curriculum.compute",
        "command.reset",
        "curriculum.reset",
        "action.reset",
        "observation.reset",
        "reward.reset",
        "cost.reset",
        "termination.reset",
        "event.reset",
        "scene.post_reset_relaxation",
        "observation.compute",
        "reward.compute:0.0",
        "cost.compute:0.0",
    ]


def test_articulation_reset_resets_joint_interface_after_restoring_state(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_reset_bodies(_bodies, _transforms):
        calls.append("bodies")

    def fake_reset_constraints(_constraints, rebind=False):
        assert rebind is False
        calls.append("constraints")

    monkeypatch.setattr("agxcave.agxenvs.assets.articulation.reset_bodies", fake_reset_bodies)
    monkeypatch.setattr("agxcave.agxenvs.assets.articulation.reset_constraints", fake_reset_constraints)

    articulation = Articulation.__new__(Articulation)
    articulation._bodies = []
    articulation._body_transforms = []
    articulation._constraints = []
    articulation._assembly_transform = SimpleNamespace(
        getTranslate=lambda: "translate",
        getRotate=lambda: "rotate",
    )
    articulation._assembly = SimpleNamespace(
        setPosition=lambda value: calls.append(f"position:{value}"),
        setRotation=lambda value: calls.append(f"rotation:{value}"),
    )
    articulation.joint_interface = SimpleNamespace(reset=lambda: calls.append("joint_interface"))

    articulation.reset()

    assert calls == [
        "bodies",
        "constraints",
        "position:translate",
        "rotation:rotate",
        "joint_interface",
    ]


def test_articulation_cache_body_transforms_is_initialization_only():
    articulation = Articulation.__new__(Articulation)
    articulation._is_initializing = False

    with pytest.raises(RuntimeError, match="asset is being initialized"):
        articulation._cache_body_transforms()


def test_articulation_relaxation_defaults_to_reference_body(monkeypatch: pytest.MonkeyPatch):
    captured_body_names: list[str] = []
    resolved_body_names: list[str] = []

    def fake_velocity_status_for_bodies(*, name, body_cfgs, bodies):
        captured_body_names.extend(body_cfg.body for body_cfg in body_cfgs)
        assert len(bodies) == 1
        return ResetRelaxationStatus(relaxed=True, name=name)

    monkeypatch.setattr(
        "agxcave.agxenvs.assets.articulation.velocity_status_for_bodies",
        fake_velocity_status_for_bodies,
    )

    articulation: Any = Articulation.__new__(Articulation)
    articulation.cfg = SimpleNamespace(
        relaxation=RelaxationCfg(),
        reference_body_name="ReferenceBody",
        name=None,
        model_name="Model",
    )
    articulation.get_rigid_body = lambda body_name: resolved_body_names.append(body_name) or object()

    status = articulation.reset_relaxation_status()

    assert status.relaxed is True
    assert captured_body_names == ["ReferenceBody"]
    assert resolved_body_names == ["ReferenceBody"]


def test_articulation_relaxation_uses_explicit_relaxation_bodies(monkeypatch: pytest.MonkeyPatch):
    captured_body_cfgs: list[tuple[str, float, float]] = []
    resolved_body_names: list[str] = []

    def fake_velocity_status_for_bodies(*, name, body_cfgs, bodies):
        captured_body_cfgs.extend(
            (body_cfg.body, body_cfg.max_linear_velocity, body_cfg.max_angular_velocity) for body_cfg in body_cfgs
        )
        assert len(bodies) == 2
        return ResetRelaxationStatus(relaxed=True, name=name)

    monkeypatch.setattr(
        "agxcave.agxenvs.assets.articulation.velocity_status_for_bodies",
        fake_velocity_status_for_bodies,
    )

    articulation: Any = Articulation.__new__(Articulation)
    articulation.cfg = SimpleNamespace(
        relaxation=RelaxationCfg(
            bodies=(
                RelaxedBodyCfg(body="FrontFrame", max_linear_velocity=0.1, max_angular_velocity=0.2),
                RelaxedBodyCfg(body="RearFrame", max_linear_velocity=0.3, max_angular_velocity=0.4),
            )
        ),
        reference_body_name="ReferenceBody",
        name=None,
        model_name="Model",
    )
    articulation.get_rigid_body = lambda body_name: resolved_body_names.append(body_name) or object()

    status = articulation.reset_relaxation_status()

    assert status.relaxed is True
    assert captured_body_cfgs == [
        ("FrontFrame", 0.1, 0.2),
        ("RearFrame", 0.3, 0.4),
    ]
    assert resolved_body_names == ["FrontFrame", "RearFrame"]


@pytest.mark.parametrize("asset_cls", [KomatsuExcavator, Forwarder895])
def test_vehicle_reset_does_not_step_simulation(asset_cls, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    monkeypatch.setattr(Articulation, "reset", lambda self: calls.append("reset"))

    asset = asset_cls.__new__(asset_cls)
    asset.sim = SimpleNamespace(stepForward=lambda: calls.append("step"))

    asset.reset()

    assert calls == ["reset"]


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
