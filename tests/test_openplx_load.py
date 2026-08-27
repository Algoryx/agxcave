import os
from pathlib import Path

import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets import Articulation, OpenPlxRigidBody, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.openplx_load import OpenPLXArticulation, OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg

OPENPLX_TEST_DATA = Path(__file__).parent / "data/openplx"


def test_openplx_rigid_body_uses_configured_load_class(application):
    loads = []

    class RecordingOpenPLXLoad(OpenPLXLoad):
        def __init__(self, cfg):
            self.assembly_accesses = 0
            super().__init__(cfg)
            loads.append(self)

        @property
        def assembly(self):
            self.assembly_accesses += 1
            return super().assembly

    asset = OpenPlxRigidBody(
        OpenPlxRigidBodyCfg(
            plx_cfg=OpenPLXLoadCfg(
                class_type=RecordingOpenPLXLoad,
                model_path=OPENPLX_TEST_DATA / "cube.openplx",
                bundle_name="dummy_bundle",
                model_name="cube",
            ),
            body_name="cube_body",
            material_name="OpenPlxTestMaterial",
        )
    )

    assert len(loads) == 1
    assert loads[0].cfg is asset.cfg.plx_cfg
    assert loads[0].assembly_accesses == 1
    assert isinstance(asset, OpenPlxRigidBody)


def test_articulation_uses_configured_openplx_load_class():
    loads = []

    class RecordingOpenPLXArticulation(OpenPLXArticulation):
        def __init__(self, cfg):
            self.result_accesses = 0
            self.assembly_accesses = 0
            super().__init__(cfg)
            loads.append(self)

        @property
        def openplx_result(self):
            self.result_accesses += 1
            return super().openplx_result

        @property
        def assembly(self):
            self.assembly_accesses += 1
            return super().assembly

    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )

    try:
        cfg = FRANKA_PANDA_CFG.copy()  # type: ignore
        cfg.plx_cfg.class_type = RecordingOpenPLXArticulation
        robot = Articulation(cfg)

        assert len(loads) == 1
        assert loads[0].cfg is robot.cfg.plx_cfg
        assert loads[0].result_accesses == 1
        assert loads[0].assembly_accesses == 1
        assert robot.get_rigid_body(cfg.reference_body_name) is not None
    finally:
        sim_ctx.close()
