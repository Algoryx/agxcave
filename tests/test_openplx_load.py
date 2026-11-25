import os
from pathlib import Path

import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

import agxOpenPLX
import agxOSG

from agxcave.agxenvs.assets import Articulation, OpenPlxRigidBody, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.openplx_load import OpenPLXArticulation, OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


OPENPLX_TEST_DATA = Path(__file__).parent / "data/openplx"


@pytest.mark.parametrize("map_visuals", [False, True])
@pytest.mark.parametrize("attach_visuals", [False, True])
def test_agx_application_loader_visual_mapping_contract(tmp_path, map_visuals, attach_visuals):
    """Flag changes to AGX's option override and null-root behavior on upgrades."""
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
        ctx = SimulationContext(SimulationCfg(headless=True, render_interval=1), agx_args=None)
        cleanup.callback(ctx.close)
        root = ctx.root
        assert root is not None, "Graphics initialization must create a scene root."
        assert not ctx.app.getEnableDebugRenderer()
        children = root.getNumChildren()
        options = agxOpenPLX.OptParams().withModelName("cube").withMapVisuals(map_visuals)
        result = ctx.app.loadOpenPlxFile(
            str(model),
            root if attach_visuals else None,
            options,
        )
        assert result.visualsAdded(), (
            "AGX application loader no longer unconditionally maps authored visuals. "
            "Revisit OpenPLXLoad's visual-mapping assumptions."
        )
        assembly = result.assembly().get()
        body = assembly.getRigidBodies()[0]
        assert len(body.getGeometries()) == 2
        ctx.step(render=True)
        assert not ctx.app.getEnableDebugRenderer()
        nodes = [agxOSG.findGeometryNode(geometry, root) for geometry in body.getGeometries()]
        assert any(node is not None for node in nodes) == attach_visuals
        if not attach_visuals:
            assert root.getNumChildren() == children


def test_openplx_load_rejects_missing_model(application):
    cfg = OpenPLXLoadCfg(
        namespace=None,
        model_name="box",
        model_path=Path(__file__).parent / "data/openplx/cube.openplx",
    )

    with pytest.raises(RuntimeError, match="No model 'box' found"):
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
