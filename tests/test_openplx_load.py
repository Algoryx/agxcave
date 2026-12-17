import os
from pathlib import Path

import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

import agxOpenPLX
import agxRender
import agxRenderOpenPLX

from agxcave.agxenvs.assets import Articulation, OpenPlxRigidBody, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.openplx_load import OpenPLXArticulation, OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.openplx import get_agx_name


OPENPLX_TEST_DATA = Path(__file__).parent / "data/openplx"


@pytest.mark.parametrize("map_visuals", [False, True])
@pytest.mark.parametrize("render_interval", [0, pytest.param(1, marks=pytest.mark.requires_gpu)])
def test_agx_application_loader_visual_mapping_contract(tmp_path, map_visuals, render_interval):
    """The native loader maps visuals regardless of the option or viewer session."""
    model = tmp_path / "cube.openplx"
    model.write_text(
        """cube is Physics3D.System:
    cube_body is Physics3D.Bodies.RigidBody:
        geometry is Physics3D.Geometries.Box:
            size: {2.0, 2.0, 2.0}
        visual is Visuals.Geometries.Box:
            size: {2.0, 2.0, 2.0}
        inertia.mass: 1.0
""",
        encoding="utf-8",
    )
    with CleanupStack() as cleanup:
        ctx = SimulationContext(SimulationCfg(headless=True, render_interval=render_interval), agx_args=None)
        cleanup.callback(ctx.close)
        options = agxOpenPLX.OptParams().withModelName("cube").withMapVisuals(map_visuals)
        result = agxRenderOpenPLX.loadOpenPlxFile(
            ctx.sim,
            str(model),
            options,
        )
        assert result.visualsAdded(), (
            "AGX application loader no longer unconditionally maps authored visuals. "
            "Revisit OpenPLXLoad's visual-mapping assumptions."
        )
        assembly = result.assembly().get()
        assert assembly is not None
        body = assembly.getRigidBodies()[0].get()
        assert len(body.getGeometries()) == 2
        ctx.step(render=True)
        assert sum(agxRender.findVisual(geometry).isValid() for geometry in body.getGeometries()) == 1
        for geometry in body.getGeometries():
            visual = agxRender.findVisual(geometry)
            # Authored visuals replace collision-shape rendering. Only the
            # extra, non-colliding geometry receives a visual handle.
            assert visual.isValid() == (not geometry.getEnableCollisions())
            if visual.isValid():
                assert agxRender.getVisualVisible(visual)
        assert any(candidate == body for candidate in ctx.sim.getRigidBodies())


def test_openplx_load_rejects_missing_model(application):
    cfg = OpenPLXLoadCfg(
        namespace=None,
        model_name="box",
        model_path=Path(__file__).parent / "data/openplx/cube.openplx",
    )

    with pytest.raises(RuntimeError, match="No model box could be found"):
        cfg.class_type(cfg).load()


def test_openplx_load_without_namespace(application):
    cfg = OpenPLXLoadCfg(
        namespace=None,
        model_name="cube",
        model_path=Path(__file__).parent / "data/openplx/cube.openplx",
    )
    cfg.class_type(cfg).load()


def test_openplx_load_with_empty_namespace(application):
    cfg = OpenPLXLoadCfg(
        namespace="",
        model_name="cube",
        model_path=Path(__file__).parent / "data/openplx/cube.openplx",
    )
    cfg.class_type(cfg).load()


def test_openplx_load_rejects_incorrect_namespace(application):
    cfg = FRANKA_PANDA_CFG.plx_cfg.copy()
    cfg.namespace = "Panda"

    with pytest.raises(ValueError, match="does not match loaded namespace"):
        OpenPLXArticulation(cfg).load()


def test_panda_snap_uses_authored_world_anchor(simulation):
    """This test fails if the pandas world is not anchored to the origin."""
    cfg = FRANKA_PANDA_CFG.plx_cfg.copy()
    cfg.visible = False
    result, _ = OpenPLXArticulation(cfg).load()

    scene = result.scene()
    assert scene is not None
    world_position = scene.getObject("world.kinematics.local_transform.position")
    assert world_position is not None
    # SNAP can compute the same position, but its generated value has no owner.
    assert world_position.getOwner() is not None, "Panda's URDF world must have an authored SNAP anchor"
    assert tuple(world_position.getNumber(axis) for axis in "xyz") == pytest.approx((0.0, 0.0, 0.0))

    base = simulation.getRigidBody(get_agx_name(result, "panda_link0"))
    first_link = simulation.getRigidBody(get_agx_name(result, "panda_link1"))
    assert base is not None
    assert first_link is not None

    assert tuple(base.getPosition()) == pytest.approx((0.0, 0.0, 0.0))
    # The Panda URDF places the first joint 333 mm above the base.
    assert tuple(first_link.getPosition() - base.getPosition()) == pytest.approx((0.0, 0.0, 0.333))


def test_panda_hand_lock_attaches_to_gripper_palm(sim_ctx):
    cfg = OpenPLXLoadCfg(
        namespace="Panda.Variants",
        model_name="PandaWithHand",
        model_path=FRANKA_PANDA_CFG.plx_cfg.model_path.with_name("PandaHand.openplx"),
        visible=False,
    )
    result, _ = OpenPLXLoad(cfg).load()

    lock = sim_ctx.sim.getConstraint(get_agx_name(result, "hand_lock"))
    assert lock is not None
    assert {lock.getBodyAt(i).getName() for i in range(lock.getNumBodies())} == {
        get_agx_name(result, "panda.panda_link7"),
        get_agx_name(result, "hand.palm"),
    }


def test_openplx_rigid_body_uses_configured_load_class(application):
    loads = []

    class RecordingOpenPLXLoad(OpenPLXLoad):
        def __init__(self, cfg):
            self.load_calls = 0
            super().__init__(cfg)
            loads.append(self)

        def load(self):
            self.load_calls += 1
            return super().load()

    with CleanupStack() as cleanup:
        asset = OpenPlxRigidBody(
            OpenPlxRigidBodyCfg(
                plx_cfg=OpenPLXLoadCfg(
                    class_type=RecordingOpenPLXLoad,
                    model_path=OPENPLX_TEST_DATA / "cube.openplx",
                    namespace=None,
                    model_name="cube",
                ),
                body_name="cube_body",
                material_name="OpenPlxTestMaterial",
            )
        )
        cleanup.callback(asset.close)

        assert len(loads) == 1
        assert loads[0].cfg is asset.cfg.plx_cfg
        assert loads[0].load_calls == 1
        assert isinstance(asset, OpenPlxRigidBody)


def test_articulation_uses_configured_openplx_load_class():
    loads = []

    class RecordingOpenPLXArticulation(OpenPLXArticulation):
        def __init__(self, cfg):
            self.load_calls = 0
            super().__init__(cfg)
            loads.append(self)

        def load(self):
            self.load_calls += 1
            return super().load()

    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        cfg = FRANKA_PANDA_CFG.copy()
        cfg.plx_cfg.class_type = RecordingOpenPLXArticulation
        robot = Articulation(cfg)
        cleanup.callback(robot.close)

        assert len(loads) == 1
        assert loads[0].cfg is robot.cfg.plx_cfg
        assert loads[0].load_calls == 1
        assert robot.get_rigid_body(cfg.reference_body_name).getName() == cfg.plx_cfg.get_full_name(
            cfg.reference_body_name
        )


@pytest.mark.parametrize("alpha", [None, 1.0, 0.98, 0.22])
def test_openplx_load_honors_authored_transparency_without_changing_opaque_materials(application, tmp_path, alpha):
    material = ""
    assignment = ""
    if alpha is not None:
        material = f"""const Finish is Visuals.Materials.Material:
    with Visuals.Materials.SurfaceFeatures.BaseColor
    with Visuals.Materials.SurfaceFeatures.Transparency
    base_color_tint: {{0.4, 0.5, 0.6, 1.0}}
    alpha: {alpha}

"""
        assignment = "            material: Finish\n"
    model = tmp_path / "transparency.openplx"
    model.write_text(
        material
        + """TransparencySample is Physics3D.System:
    body is Physics3D.Bodies.RigidBody:
        inertia.mass: 1.0
        collision is Physics3D.Geometries.Box:
            size: {0.1, 0.1, 0.1}
        visual is Visuals.Geometries.Box:
            size: {0.1, 0.1, 0.1}
"""
        + assignment
    )
    result, _ = OpenPLXLoad(OpenPLXLoadCfg(namespace=None, model_path=model, model_name="TransparencySample")).load()
    visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
    assert len(visuals) == 1
    handle = agxRender.findVisual(visuals[0])
    expected = agxRender.BlendMode.ALPHA if alpha is not None and alpha < 1.0 else agxRender.BlendMode.OPAQUE
    assert agxRender.getBlendMode(handle) == expected


def test_excavator_glass_uses_alpha_blending(application):
    assets = Path(__file__).resolve().parents[1] / "agxcave/agxenvs/assets"
    result, _ = OpenPLXLoad(
        OpenPLXLoadCfg(
            namespace="excavator",
            model_path=assets / "KomatsuExcavator/openPLX/excavatorPC138US.openplx",
            model_name="KomatsuExcavator",
        )
    ).load()
    visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
    for name, expected in (
        (".Body.visual_FrontWindow", agxRender.BlendMode.ALPHA),
        (".Body.visual_CabinBottom", agxRender.BlendMode.OPAQUE),
    ):
        matching = [geometry for geometry in visuals if name in str(geometry.getName())]
        assert matching, name
        assert all(agxRender.getBlendMode(agxRender.findVisual(geometry)) == expected for geometry in matching)


def test_unitree_h1_uses_authored_visual_finishes(application):
    result, _ = OpenPLXArticulation(UNITREE_H1_CFG.plx_cfg).load()
    visuals = {
        str(geometry.getRigidBody().getName()).rsplit(".", 1)[-1]: agxRender.findVisual(geometry)
        for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries()
    }
    assert len(visuals) == 21
    expected = {
        "left_ankle_link": ((0.045, 0.048, 0.051, 1.0), 0.78),
        "right_ankle_link": ((0.045, 0.048, 0.051, 1.0), 0.78),
        "logo_link": ((0.90, 0.90, 0.90, 1.0), 0.50),
    }
    assert expected.keys() <= visuals.keys()
    satin_housing = ((0.062, 0.069, 0.077, 1.0), 0.44)
    for link, visual in visuals.items():
        rgba, roughness = expected.get(link, satin_housing)
        assert visual.isValid()
        color = agxRender.getBaseColor(visual)
        assert (color.x(), color.y(), color.z(), color.w()) == pytest.approx(rgba)
        assert agxRender.getRoughness(visual) == pytest.approx(roughness)
        assert agxRender.getMetalness(visual) == pytest.approx(0.0)


@pytest.mark.parametrize("disable_base_collisions", [False, True])
def test_articulation_registers_only_collision_enabled_physical_geometries(sim_ctx, disable_base_collisions):
    import agxSensor

    cfg = FRANKA_PANDA_CFG.copy()

    class ConfiguredOpenPLXArticulation(OpenPLXArticulation):
        def load(self):
            result, assembly = super().load()
            if disable_base_collisions:
                body = assembly.getRigidBody(cfg.plx_cfg.get_full_name(cfg.reference_body_name))
                assert body is not None
                for geometry in body.getGeometries():
                    if geometry.getName().endswith(".contact_geometry"):
                        geometry.setEnableCollisions(False)
            return result, assembly

    cfg.plx_cfg.class_type = ConfiguredOpenPLXArticulation
    robot = Articulation(cfg)
    try:
        environment = agxSensor.Environment.getOrCreate(sim_ctx.sim)
        assert environment is not None
        robot.add_to_sensor_environment(environment)
        physical_count = visual_count = disabled_count = 0
        for body in robot.assembly.getRigidBodies():
            for geometry in body.getGeometries():
                if geometry.getName().endswith(".contact_geometry"):
                    if disable_base_collisions and body.getName() == cfg.plx_cfg.get_full_name(cfg.reference_body_name):
                        assert geometry.isEnabled()
                        assert not geometry.getEnableCollisions()
                        assert not environment.remove(geometry), "Collision-disabled physical geometry was registered"
                        disabled_count += 1
                    else:
                        assert environment.remove(geometry), "Physical geometry was not registered"
                        physical_count += 1
                else:
                    assert not environment.remove(geometry), "Visual geometry was registered"
                    visual_count += 1
        assert physical_count > 0
        assert visual_count > 0
        assert disabled_count == int(disable_base_collisions)
    finally:
        robot.close()
