"""Native frame ownership, reset semantics, and authoritative goal consumers."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import agx
import agxRender
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import MeshRigidBodyCfg
from agxcave.agxenvs.managers.command_manager import CommandManager
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.commands.commands_cfg import UniformPositionCommandCfg
from agxcave.agxenvs.mdp.events import sample_reach_target_pos
from agxcave.agxenvs.scene import Frame, FrameCfg, InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene import frame as frame_module
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
from agxcave.agxenvs.utils import agx_math
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.excavator.mdp.rewards import stone_goal_tracking
from agxcave.agxtasks.excavator.mdp.terminations import stone_position_reached


@configclass
class _FramesSceneCfg(InteractiveSceneCfg):
    target: FrameCfg = FrameCfg(pos=(1.0, 2.0, 3.0), rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
    other: FrameCfg = FrameCfg(pos=(4.0, 5.0, 6.0))


def test_frame_pose_accessors_update_world_pose_and_reset(sim_ctx):
    cfg = _FramesSceneCfg().target
    frame = Frame(cfg)
    expected_pose: agx_math.AgxPose = (agx_math.quat_from(0.2, -0.4, 0.6), agx.Vec3(4.0, 5.0, 6.0))
    frame.set_pose(expected_pose)

    rotation, position = frame.get_pose()
    assert tuple(position) == pytest.approx((4.0, 5.0, 6.0))
    assert tuple(frame.get_position()) == pytest.approx((4.0, 5.0, 6.0))
    for axis in (agx.Vec3.X_AXIS(), agx.Vec3.Y_AXIS(), agx.Vec3.Z_AXIS()):
        assert tuple(rotation * axis) == pytest.approx(tuple(expected_pose[0] * axis))
        assert tuple(frame.observer_frame.getTransform().transformVector(axis)) == pytest.approx(
            tuple(expected_pose[0] * axis)
        )

    frame.set_position((7.0, 8.0, 9.0))
    rotation, position = frame.get_pose()
    assert tuple(position) == pytest.approx((7.0, 8.0, 9.0))
    assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx(tuple(expected_pose[0] * agx.Vec3.X_AXIS()))

    frame.reset()
    rotation, position = frame.get_pose()
    assert tuple(position) == pytest.approx(cfg.pos)
    assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx((0.0, 1.0, 0.0))


def test_multiple_frames_reset_before_events_and_follow_simulation_lifetime():
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
        cleanup.callback(sim_ctx.close)
        sim = sim_ctx.sim
        with CleanupStack() as scene_cleanup:
            scene = InteractiveScene(_FramesSceneCfg(), sim_ctx)
            scene_cleanup.callback(scene.close)
            env = cast(ManagerBasedEnv, SimpleNamespace(scene=scene))
            target = scene.frames["target"]
            native = target.observer_frame
            assert list(scene.frames) == ["target", "other"]
            assert native.getName() == "target"
            assert sim.getObserverFrame("target") == native
            assert native != scene.frames["other"].observer_frame
            for _ in range(3):
                native.setTransform(agx.AffineMatrix4x4())
                scene.reset()
                assert tuple(target.get_position()) == pytest.approx((1.0, 2.0, 3.0))
                # Verify rotation by its effect on a vector, avoiding quaternion sign ambiguity.
                assert tuple(native.getTransform().transformVector(agx.Vec3.X_AXIS())) == pytest.approx((0.0, 1.0, 0.0))
            # Reset events establish the final goal without changing its orientation or other frames.
            sample_reach_target_pos(env, {"x": (7.0, 7.0), "y": (8.0, 8.0), "z": (9.0, 9.0)})
            assert tuple(target.get_position()) == pytest.approx((7.0, 8.0, 9.0))
            assert tuple(scene.frames["other"].get_position()) == pytest.approx((4.0, 5.0, 6.0))
            assert tuple(native.getTransform().transformVector(agx.Vec3.X_AXIS())) == pytest.approx((0.0, 1.0, 0.0))
            with pytest.raises(KeyError, match="missing"):
                sample_reach_target_pos(env, frame_cfg=SceneEntityCfg(name="missing"))
            assert not hasattr(env, "reach_target_pos")
        # Scene teardown hides visuals; native observers live until SimulationContext.close().
        assert sim.getObserverFrame("target") == native
        assert sim.getObserverFrame("other") is not None
    assert sim.getObserverFrame("target") is None
    assert sim.getObserverFrame("other") is None


@pytest.mark.parametrize("debug_vis", [False, True])
def test_frame_visual_toggle_detaches_axes_and_keeps_native_observer(sim_ctx, debug_vis):
    with CleanupStack() as cleanup:
        frame = Frame(FrameCfg(name="visual_frame", debug_vis=debug_vis))
        cleanup.callback(frame.set_debug_vis, False)
        assert (frame._axes is not None) is debug_vis
        for _ in range(3):
            frame.set_debug_vis(True)
            axes = frame._axes
            assert axes is not None and agxRender.hasAxes(axes)
            frame.set_debug_vis(True)
            assert frame._axes is axes
            frame.set_debug_vis(False)
            assert not agxRender.hasAxes(axes)
            frame.set_position((3.0, 2.0, 1.0))
            assert tuple(frame.get_position()) == pytest.approx((3.0, 2.0, 1.0))
            frame.set_debug_vis(True)
    frame.set_debug_vis(False)
    assert sim_ctx.sim.getObserverFrame("visual_frame") == frame.observer_frame
    assert frame._axes is None


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"rot": (0.0, 0.0, 0.0, 0.0)}, "unit quaternion"),
        ({"rot": (1.0, 1.0, 1.0, 1.0)}, "unit quaternion"),
        ({"rot": (0.0, 0.0, float("inf"), 1.0)}, "unit quaternion"),
        ({"visual_scale": 0.0}, "visual_scale"),
        ({"visual_scale": float("inf")}, "visual_scale"),
    ],
)
def test_frame_validates_config_at_consumption(monkeypatch, settings, message):
    def unexpected_simulation():
        pytest.fail("Invalid frame configuration must be rejected before accessing the simulation.")

    monkeypatch.setattr(frame_module, "simulation", unexpected_simulation)
    cfg = FrameCfg()
    for name, value in settings.items():
        setattr(cfg, name, value)
    with pytest.raises(ValueError, match=message):
        Frame(cfg)


def test_stone_consumers_follow_live_named_target_and_preserve_distance_math(sim_ctx):
    @configclass
    class StoneSceneCfg(_FramesSceneCfg):
        stone: MeshRigidBodyCfg = MeshRigidBodyCfg(
            mesh_file=Path(__file__).resolve().parents[1] / "agxcave/agxenvs/assets/convex_stones/convex_rock2.obj",
            mesh_type="convex",
        )

    with CleanupStack() as cleanup:
        scene = InteractiveScene(StoneSceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        scene.rigid_bodies["stone"].body.setCmPosition(agx.Vec3(7.0, 8.0, 9.0))
        env = SimpleNamespace(scene=scene, device="cpu", extras={})
        stone_cfg = SceneEntityCfg(name="stone")
        scene.frames["other"].set_position((7.0, 8.0, 9.0))
        target_cfg = SceneEntityCfg(name="other")
        assert stone_goal_tracking(env, stone_cfg, SceneEntityCfg(name="robot"), target_cfg=target_cfg).item() == 1.0
        assert stone_position_reached(env, stone_cfg, target_cfg=target_cfg).item()
        scene.frames["other"].set_position((8.0, 8.0, 9.0))
        reward = stone_goal_tracking(env, stone_cfg, SceneEntityCfg(name="robot"), target_cfg=target_cfg)
        assert reward.item() == pytest.approx(1.0 - math.tanh(1.0 / 0.3), abs=1e-7)
        # Termination intentionally measures YZ only, while reward uses XYZ.
        assert stone_position_reached(env, stone_cfg, target_cfg=target_cfg).item()
        scene.frames["other"].set_position((7.0, 9.0, 9.0))
        assert not stone_position_reached(env, stone_cfg, target_cfg=target_cfg).item()


def test_command_markers_are_private_and_hidden_for_teardown(sim_ctx, monkeypatch):
    create_axes = agxRender.createAxes
    handles = []

    def record_axes(frame, scale):
        handle = create_axes(frame, scale)
        handles.append(handle)
        return handle

    def active_axes():
        return sum(agxRender.hasAxes(handle) for handle in handles)

    monkeypatch.setattr(agxRender, "createAxes", record_axes)
    measured = Frame(FrameCfg(name="ee_frame"))
    with CleanupStack() as cleanup:
        scene = InteractiveScene(_FramesSceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        env = cast(ManagerBasedEnv, SimpleNamespace(scene=scene, device="cpu"))
        cfg = UniformPositionCommandCfg(frame_name="ee_frame", position_range={}, debug_vis=True)
        manager = CommandManager({"first": cfg, "second": cfg.copy()}, env)
        cleanup.callback(manager.set_debug_vis, False)
        marker_names = [f"command_goal_{id(manager.get_term(name)):x}" for name in manager.active_terms]
        markers = [sim_ctx.sim.getObserverFrame(name) for name in marker_names]
        assert all(marker is not None for marker in markers)
        assert markers[0] != markers[1]
        assert active_axes() == 2
        manager.set_debug_vis(False)
        assert active_axes() == 0
        manager.set_override("first", torch.tensor([10.0, 11.0, 12.0]))
        assert tuple(markers[0].getPosition()) == pytest.approx((10.0, 11.0, 12.0))
        assert tuple(scene.frames["target"].get_position()) == pytest.approx((1.0, 2.0, 3.0))
        manager.set_debug_vis(True)
        manager.set_debug_vis(True)
        assert active_axes() == 2
    assert active_axes() == 0
    assert sim_ctx.sim.getObserverFrame("ee_frame") == measured.observer_frame
    for name in marker_names:
        assert sim_ctx.sim.getObserverFrame(name) is not None
