"""Exercise articulation initialization hooks with AGX assembly additions."""

import os
from typing import override

import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip("Source the AGX Dynamics environment before running articulation tests.", allow_module_level=True)

import agx
import agxCollide
import agxSDK

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("component_enabled", [False, True], ids=["disabled-body", "enabled-body"])
def test_initialization_caches_model_components_before_capturing_additional_state(
    sim_ctx, monkeypatch: pytest.MonkeyPatch, component_enabled: bool
):
    events = []
    original_cache = Articulation._cache_body_transforms
    original_set_joint_positions = Articulation.set_joint_positions

    def record_joint_positions(articulation, joint_positions, rebind=False):
        original_set_joint_positions(articulation, joint_positions, rebind=rebind)
        events.append("joint-pose")

    def record_cache(articulation):
        events.append("cache")
        original_cache(articulation)

    monkeypatch.setattr(Articulation, "_cache_body_transforms", record_cache)
    monkeypatch.setattr(Articulation, "set_joint_positions", record_joint_positions)

    class ArticulationWithComponent(Articulation):
        @override
        def _initialize_model_components(self) -> None:
            events.append("components")
            assert tuple(self.assembly.getPosition()) == pytest.approx(self.cfg.init_state.pos)
            assert tuple(self.assembly.getRotation()) == pytest.approx(self.cfg.init_state.rot)
            self.original_mass = sum(body.getMassProperties().getMass() for body in self._collect_bodies())
            self.component_material = agx.Material("ComponentMaterial")
            geometry = agxCollide.Geometry(agxCollide.Sphere(0.1))
            geometry.setMaterial(self.component_material)
            self.component_body = agx.RigidBody()
            self.component_body.setName("ComponentBody")
            self.component_body.add(geometry)
            self.component_body.getMassProperties().setMass(3.0)
            self.component_body.setPosition(self.ref_body.getPosition() + agx.Vec3(0.2, 0.3, 0.4))
            self.component_body.setEnable(component_enabled)
            self.component_constraint = agx.LockJoint(self.component_body, self.ref_body)
            self.component_constraint.setName("ComponentConstraint")
            component = agxSDK.Assembly()
            component.add(self.component_body)
            component.add(self.component_constraint)
            self.assembly.add(component)

        @override
        def _capture_additional_reset_state(self) -> None:
            events.append("additional-state")
            assert self.component_body in self._bodies
            assert self.component_constraint in self._constraints
            assert self.get_material("ComponentMaterial").getName() == self.component_material.getName()
            assert self.get_mass() == pytest.approx(self.original_mass + 3.0)

    cfg = FRANKA_PANDA_CFG.copy()
    cfg.plx_cfg.visible = False
    cfg.init_state.pos = (1.0, -2.0, 0.5)
    root_rotation = agx.Quat(0.3, agx.Vec3.Z_AXIS())
    cfg.init_state.rot = (root_rotation.x(), root_rotation.y(), root_rotation.z(), root_rotation.w())
    with CleanupStack() as cleanup:
        robot = ArticulationWithComponent(cfg)
        cleanup.callback(robot.close)
        assert events == ["joint-pose", "components", "cache", "additional-state"]
        assert not robot._is_initializing
        position = tuple(robot.component_body.getPosition())
        rotation = tuple(robot.component_body.getRotation())

        for _ in range(2):
            robot.set_root_pose((3.0, 4.0, 5.0), (0.0, 0.0, 0.0, 1.0))
            robot.component_body.setPosition(agx.Vec3(6.0, 7.0, 8.0))
            robot.component_body.setVelocity(agx.Vec3(1.0, 2.0, 3.0))
            robot.component_body.setAngularVelocity(agx.Vec3(0.1, 0.2, 0.3))
            with pytest.raises(RuntimeError, match="only be called while an asset is being initialized"):
                robot._refresh_cached_members()
            robot.reset()
            assert tuple(robot.assembly.getPosition()) == pytest.approx(cfg.init_state.pos)
            assert tuple(robot.assembly.getRotation()) == pytest.approx(cfg.init_state.rot)
            assert tuple(robot.component_body.getPosition()) == pytest.approx(position)
            assert tuple(robot.component_body.getRotation()) == pytest.approx(rotation)
            assert robot.component_body.getVelocity().length() == pytest.approx(0.0)
            assert robot.component_body.getAngularVelocity().length() == pytest.approx(0.0)
            assert robot.component_body.isEnabled() is component_enabled

        assert events == ["joint-pose", "components", "cache", "additional-state"]
