"""Native geometry, registration and lifecycle coverage for H1 external deformers."""

import agx
import agxCollide
import agxSDK
import agxTerrain
import numpy as np
import pytest
import openplx

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import (
    UNITREE_H1_CFG,
    UNITREE_H1_DEFORMABLE_CFG,
    UNITREE_H1_FOOT_BODY_NAMES,
)
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


def _required_object(parent: openplx.Object, path: str) -> openplx.Object:
    obj = parent.getObject(path)
    assert obj is not None, f"Missing OpenPLX object {path!r} in {parent.getName()!r}"
    return obj


def _terrain() -> DeformableTerrain:
    return DeformableTerrain(
        DeformableTerrainCfg(
            name="H1DeformerTestTerrain",
            terrain_material="snow",
            num_elements_x=51,
            num_elements_y=51,
            element_size=0.04,
            max_depth=0.5,
        )
    )


def test_deformers_have_four_vertical_faces_per_original_foot(sim_ctx: SimulationContext) -> None:
    with CleanupStack() as cleanup:
        terrain = _terrain()
        cleanup.callback(terrain.close)
        robot = Articulation(UNITREE_H1_DEFORMABLE_CFG)
        cleanup.callback(sim_ctx.sim.remove, robot.assembly)
        cleanup.callback(robot.close)
        tools = agxSDK.TerrainToolInstanceRefVector()
        assert not agxTerrain.Shovel.findAll(sim_ctx.sim)
        assert len(robot.joint_interface.joints) == 19
        assert robot.assembly.collect(tools) == 2
        scene = robot.openplx_result.scene()
        assert scene is not None
        plane_names = ("plane1_front", "plane2_left", "plane3_back", "plane4_right")
        expected_normals = ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))
        for name, tool in zip(UNITREE_H1_FOOT_BODY_NAMES, tools, strict=True):
            assert tool.getSimulation() == sim_ctx.sim
            assert tool.getName() == f"{robot.get_rigid_body(name).getName()}_ExternalDeformer"
            foot = _required_object(scene, name)
            assert foot.getBool("deformer_enabled")
            for plane_name, expected_normal in zip(plane_names, expected_normals, strict=True):
                plane = _required_object(foot, plane_name)
                assert plane.getTypeNameWithNamespace() == "AGX.AGXTerrain.DeformerPlane"
                lower = _required_object(plane, "cutting_edge")
                upper = _required_object(plane, "top_edge")
                for lower_point, upper_point in ((lower.start(), upper.start()), (lower.end(), upper.end())):
                    assert (lower_point.x(), lower_point.y()) == pytest.approx((upper_point.x(), upper_point.y()))
                direction = _required_object(plane, "cutting_direction")
                assert (direction.x(), direction.y(), direction.z()) == (0, 0, -1)
                edge = np.array([lower.end().x() - lower.start().x(), lower.end().y() - lower.start().y(), 0.0])
                normal = np.cross([0, 0, -1], edge)
                assert normal / np.linalg.norm(normal) == pytest.approx(expected_normal)
        # A reset must not reconstruct tools or their native aggregate bodies.
        body_count = len(sim_ctx.sim.getRigidBodies())
        for _ in range(3):
            robot.reset()
            sim_ctx.step(render=False)
            assert all(tool.getSimulation() == sim_ctx.sim for tool in tools)
            assert len(sim_ctx.sim.getRigidBodies()) == body_count
    assert all(tool.getSimulation() is None for tool in tools)


def test_deformers_preserve_robot_mass_pose_and_joint_settings(sim_ctx: SimulationContext) -> None:
    normal_cfg = UNITREE_H1_CFG.copy()
    normal_cfg.plx_cfg.visible = False
    with CleanupStack() as cleanup:
        normal = Articulation(normal_cfg)
        cleanup.callback(sim_ctx.sim.remove, normal.assembly)
        cleanup.callback(normal.close)
        for _ in range(2):
            normal.reset()
            assert not agxTerrain.Shovel.findAll(sim_ctx.sim)
            assert len(normal.joint_interface.joints) == 19
        mass = normal.get_mass()
        joints = tuple(normal.joint_interface.joints)
        foot_positions = {name: tuple(normal.get_rigid_body(name).getPosition()) for name in UNITREE_H1_FOOT_BODY_NAMES}

    with CleanupStack() as cleanup:
        terrain = _terrain()
        cleanup.callback(terrain.close)
        cfg = UNITREE_H1_DEFORMABLE_CFG.copy()
        cfg.plx_cfg.visible = False
        robot = Articulation(cfg)
        cleanup.callback(robot.close)
        assert robot.get_mass() == pytest.approx(mass)
        assert tuple(robot.joint_interface.joints) == joints
        assert robot.cfg.controllers == normal_cfg.controllers
        for name in UNITREE_H1_FOOT_BODY_NAMES:
            assert tuple(robot.get_rigid_body(name).getPosition()) == pytest.approx(foot_positions[name])


def test_deformer_close_removes_native_tools_without_removing_unrelated_body(sim_ctx: SimulationContext) -> None:
    with CleanupStack() as cleanup:
        terrain = _terrain()
        cleanup.callback(terrain.close)
        unrelated = agx.RigidBody(agxCollide.Geometry(agxCollide.Box(0.01, 0.01, 0.01)))
        unrelated.setName("unrelated_body")
        sim_ctx.sim.add(unrelated)
        cleanup.callback(sim_ctx.sim.remove, unrelated)
        cfg = UNITREE_H1_DEFORMABLE_CFG.copy()
        cfg.plx_cfg.visible = False
        with CleanupStack() as robot_cleanup:
            robot = Articulation(cfg)
            robot_cleanup.callback(robot.close)
            tools = agxSDK.TerrainToolInstanceRefVector()
            assert robot.assembly.collect(tools) == 2
        assert sim_ctx.sim.remove(robot.assembly)
        assert all(tool.getSimulation() is None for tool in tools)
        for name in UNITREE_H1_FOOT_BODY_NAMES:
            assert sim_ctx.sim.getRigidBody(cfg.plx_cfg.get_full_name(name)) is None
        assert sim_ctx.sim.getRigidBody("unrelated_body") == unrelated


def test_openplx_can_register_deformers_before_terrain_is_added(sim_ctx: SimulationContext) -> None:
    with CleanupStack() as cleanup:
        robot = Articulation(UNITREE_H1_DEFORMABLE_CFG)
        cleanup.callback(sim_ctx.sim.remove, robot.assembly)
        cleanup.callback(robot.close)
        tools = agxSDK.TerrainToolInstanceRefVector()
        assert robot.assembly.collect(tools) == 2
        assert all(tool.getSimulation() == sim_ctx.sim for tool in tools)
        terrain = _terrain()
        cleanup.callback(terrain.close)
        sim_ctx.step(render=False)
        assert all(tool.getSimulation() == sim_ctx.sim for tool in tools)


@pytest.mark.parametrize("face_height", [0.03, 0.4])
def test_native_deformer_keeps_horizontal_lower_edge(sim_ctx: SimulationContext, face_height: float) -> None:
    """The tall face is an API diagnostic control, not proposed H1 geometry."""
    with CleanupStack() as cleanup:
        terrain = _terrain()
        cleanup.callback(terrain.close)
        body = agx.RigidBody(agxCollide.Geometry(agxCollide.Box(0.15, 0.04, 0.015)))
        body.setMotionControl(agx.RigidBody.KINEMATICS)
        body.setPosition(0.0, 0.0, 0.014)
        sim_ctx.sim.add(body)
        cleanup.callback(sim_ctx.sim.remove, body)
        lower = agx.Line(agx.Vec3(0.15, -0.04, -0.015), agx.Vec3(0.15, 0.04, -0.015))
        upper = agx.Line(agx.Vec3(0.15, -0.04, -0.015 + face_height), agx.Vec3(0.15, 0.04, -0.015 + face_height))
        tool = agxTerrain.ExternalDeformer(body, lower, upper, agx.Vec3(0, 0, -1))
        sim_ctx.sim.add(tool)
        cleanup.callback(sim_ctx.sim.remove, tool)
        face = tool.getDeformController().getDeformerCollection(0)
        face.onPreCollide(terrain.terrain)
        projected = face.getActiveZone().getRotatedCuttingEdgeWorld()
        assert tuple(projected.p2 - projected.p1) == pytest.approx((0.0, 0.08, 0.0))


def test_invalid_openplx_model_leaves_no_robot_in_simulation(sim_ctx: SimulationContext) -> None:
    with CleanupStack() as cleanup:
        terrain = _terrain()
        cleanup.callback(terrain.close)
        body_count = len(sim_ctx.sim.getRigidBodies())
        cfg = UNITREE_H1_DEFORMABLE_CFG.copy()
        cfg.plx_cfg.model_name = "UnknownDeformableH1Model"
        with pytest.raises(RuntimeError, match="(?i)model"):
            Articulation(cfg)
        assert len(sim_ctx.sim.getRigidBodies()) == body_count


@pytest.mark.parametrize(
    "edge_name,component,expected",
    [("cutting_edge", "y", -0.012), ("cutting_edge", "z", -0.07), ("top_edge", "z", -0.04)],
)
def test_authored_deformer_dimensions_match_the_original_sole(
    sim_ctx: SimulationContext, edge_name: str, component: str, expected: float
) -> None:
    with CleanupStack() as cleanup:
        robot = Articulation(UNITREE_H1_DEFORMABLE_CFG)
        cleanup.callback(sim_ctx.sim.remove, robot.assembly)
        cleanup.callback(robot.close)
        scene = robot.openplx_result.scene()
        assert scene is not None
        for foot_name in UNITREE_H1_FOOT_BODY_NAMES:
            edge = _required_object(scene, f"{foot_name}.plane1_front.{edge_name}")
            assert edge.start().x() == pytest.approx(0.194)
            assert getattr(edge.start(), component)() == pytest.approx(expected)
