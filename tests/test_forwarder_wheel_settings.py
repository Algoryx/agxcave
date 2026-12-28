"""Check wheel settings before and after the forwarder's Python initialization."""

from pathlib import Path
import shutil

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.openplx import get_agx_name


@pytest.mark.parametrize("initialize_python_asset", [False, True], ids=["openplx", "python-asset"])
@pytest.mark.parametrize("distinct_wheel_radii", [False, True], ids=["default-radii", "distinct-radii"])
def test_forwarder_wheel_motor_limits_and_rolling_resistance(
    sim_ctx: SimulationContext, tmp_path: Path, initialize_python_asset: bool, distinct_wheel_radii: bool
):
    cfg = KOMATSU_FORWARDER_CFG.copy()
    cfg.plx_cfg.visible = False
    if distinct_wheel_radii:
        # Override every wheel's radius so a reference to another tire cannot pass unnoticed.
        bundle_dir = tmp_path / "openPLX"
        shutil.copytree(cfg.plx_cfg.model_path.parent, bundle_dir)
        shutil.copyfile(cfg.plx_cfg.model_path.parent.parent / "Forwarder_895.agx", tmp_path / "Forwarder_895.agx")
        cfg.plx_cfg.model_path = bundle_dir / cfg.plx_cfg.model_path.name
        cfg.plx_cfg.model_name = "DistinctWheelRadii"
        variant = ["", "DistinctWheelRadii is PrismaticVelocityForwarder:"]
        for i, pos in enumerate(("fl", "fr", "rl", "rr")):
            variant.append(f"    FrontTire_{pos}.CollisionCylinder.radius: {0.6 + i * 0.05}")
            variant.append(f"    RearTire_{pos}.CollisionCylinder.radius: {0.8 + i * 0.05}")
        with cfg.plx_cfg.model_path.open("a", encoding="utf-8") as model_file:
            model_file.write("\n".join(variant) + "\n")
    with CleanupStack() as cleanup:
        if initialize_python_asset:
            robot = Forwarder895(cfg)
            cleanup.callback(robot.close)
            result = robot.openplx_result
        else:
            # These settings must also exist when loading without WheelBogie's Python setup.
            result, _ = cfg.plx_cfg.class_type(cfg.plx_cfg).load()
        assembly = result.assembly().get()
        assert assembly is not None

        for pos in ("fl", "fr", "rl", "rr"):
            for side in ("front", "rear"):
                tire = assembly.getRigidBody(get_agx_name(result, f"{side.capitalize()}Tire_{pos}"))
                assert tire is not None
                cylinders = [
                    geometry.getShapes()[0].asCylinder()
                    for geometry in tire.getGeometries()
                    if geometry.getEnableCollisions()
                ]
                cylinder = next(cylinder for cylinder in cylinders if cylinder is not None)
                expected_friction = cylinder.getRadius() * 0.03

                name = f"hinge_bogie_{side}_wheel_{pos}"
                constraint = assembly.getConstraint(get_agx_name(result, name))
                assert constraint is not None, name
                hinge = constraint.asHinge()
                assert hinge is not None, name

                motor = hinge.getMotor1D()
                assert not motor.getEnable(), name
                assert motor.getForceRange().lower() == pytest.approx(-40000), name
                assert motor.getForceRange().upper() == pytest.approx(40000), name

                friction = hinge.getFrictionController()
                assert friction.getEnable(), name
                assert friction.getFrictionCoefficient() == pytest.approx(expected_friction, rel=0, abs=1e-12), name
