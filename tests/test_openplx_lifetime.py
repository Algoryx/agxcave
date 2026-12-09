"""OpenPLX resources belong to assets and their simulation, not the process."""

import gc
import math
from pathlib import Path
import weakref

import agxRender
import pytest

from agxcave.agxenvs.assets import Articulation, OpenPlxRigidBody, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.openplx_load import OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext


def _cube_cfg():
    return OpenPLXLoadCfg(
        namespace=None,
        model_name="cube",
        model_path=Path(__file__).parent / "data/openplx/cube.openplx",
    )


def test_load_result_is_collectible_after_caller_releases_it(sim_ctx):
    result, assembly = OpenPLXLoad(_cube_cfg()).load()
    result_ref = weakref.ref(result)
    assert any(body in sim_ctx.sim.getRigidBodies() for body in assembly.getRigidBodies())

    del result
    gc.collect()

    assert result_ref() is None, "The loader must not retain LoadResult in a process-global registry."


def test_openplx_body_releases_load_result_after_extracting_body(sim_ctx, monkeypatch):
    result_refs = []
    load = OpenPLXLoad.load

    def record_load(loader):
        result, assembly = load(loader)
        result_refs.append(weakref.ref(result))
        return result, assembly

    monkeypatch.setattr(OpenPLXLoad, "load", record_load)
    asset = OpenPlxRigidBody(
        OpenPlxRigidBodyCfg(plx_cfg=_cube_cfg(), body_name="cube_body", material_name="LifetimeTestMaterial")
    )
    try:
        assert len(result_refs) == 1
        assert result_refs[0]() is None, "Rigid bodies must not retain the compiled OpenPLX scene."
        sim_ctx.step()
        assert all(math.isfinite(value) for value in asset.body.getPosition())
    finally:
        asset.close()


def test_close_releases_imported_visuals_without_viewer(tmp_path):
    cfg = _cube_cfg()
    model_text = cfg.model_path.read_text(encoding="utf-8")
    model_text += """        visual is Visuals.Geometries.Box:
            size: {2.0, 2.0, 2.0}
"""
    cfg.model_path = tmp_path / "visual_cube.openplx"
    cfg.model_path.write_text(model_text, encoding="utf-8")
    context = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
    try:
        result, _ = OpenPLXLoad(cfg).load()
        visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
        assert len(visuals) == 1
        geometry = visuals[0]
        handle = agxRender.findVisual(geometry)
        assert agxRender.hasVisual(handle)
    finally:
        context.close()

    assert not agxRender.hasVisual(handle)


def test_panda_initial_pose_and_simulation_are_finite(sim_ctx):
    robot = Articulation(FRANKA_PANDA_CFG.copy())
    result_ref = weakref.ref(robot.openplx_result)
    try:
        assert tuple(robot.ref_body.getPosition()) == pytest.approx(robot.cfg.init_state.pos)
        assert all(math.isfinite(joint.position) for joint in robot.joint_interface.joints.values())
        for _ in range(3):
            sim_ctx.step()
        for body in sim_ctx.sim.getRigidBodies():
            assert all(math.isfinite(value) for value in body.getPosition())
            assert all(math.isfinite(value) for value in body.getVelocity())
    finally:
        robot.close()

    assert result_ref() is None, "Closing an articulation must release its scene without waiting for GC."
    with pytest.raises(RuntimeError, match="closed"):
        robot.openplx_result
