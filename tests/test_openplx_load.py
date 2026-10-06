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

    assert len(loads) == 1
    assert loads[0].cfg is asset.cfg.plx_cfg
    assert loads[0].load_calls == 1
    assert isinstance(asset, OpenPlxRigidBody)


def test_articulation_uses_configured_openplx_load_class():
    loads = []

    class RecordingOpenPLXArticulation(OpenPLXArticulation):
        def __init__(self, cfg):
            self.load_calls = 0
            self.signal_queue_requests: list[bool] = []
            super().__init__(cfg)
            loads.append(self)

        def load(self, *, with_signal_queues: bool = True):
            self.load_calls += 1
            self.signal_queue_requests.append(with_signal_queues)
            return super().load(with_signal_queues=with_signal_queues)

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
        assert loads[0].load_calls == 1
        assert loads[0].signal_queue_requests == [False]
        assert robot.get_rigid_body(cfg.reference_body_name).getName() == cfg.plx_cfg.get_full_name(
            cfg.reference_body_name
        )
    finally:
        sim_ctx.close()
