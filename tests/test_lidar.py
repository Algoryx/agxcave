from dataclasses import replace
from typing import cast

import numpy as np
import pytest

import agx
import agxSensor

from agxcave.agxenvs.assets.articulation_cfg import ArticulationCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.rigid_body import BoxRigidBody, RigidBody
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.assets.rigid_body_collection_cfg import RigidBodyCollectionCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.sensors import (
    CameraSensorCfg,
    ContactSensorCfg,
    HeightScannerCfg,
    Lidar,
    LidarCfg,
    SensorAnchorCfg,
)
from agxcave.agxenvs.terrains.heightfield_source_cfg import NpzHeightfieldCfg
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg, RigidTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass


class BoxWithLidarMount(BoxRigidBody):
    """Rigid body with an observer frame attached."""

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        self.mount = agx.ObserverFrame("mount", self.body, agx.AffineMatrix4x4(agx.Quat(), agx.Vec3(0, 0, 0.5)))
        self.sim.add(self.mount)


@configclass
class LidarSceneCfg(InteractiveSceneCfg):
    lidar: LidarCfg = LidarCfg(
        model="Generic360HorizontalSweep10Hz",
        render_pointcloud=False,
    )
    second_lidar: LidarCfg | None = None
    camera: CameraSensorCfg | None = None
    target: BoxRigidBodyCfg | None = BoxRigidBodyCfg(
        name="target",
        size=(1.0, 2.0, 2.0),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(3.0, 0.0, 1.0)),
    )
    terrain: DeformableTerrainCfg = DeformableTerrainCfg(
        num_elements_x=17,
        num_elements_y=17,
        element_size=0.5,
        max_depth=1.0,
    )


@configclass
class RigidTerrainLidarSceneCfg(LidarSceneCfg):
    target: BoxRigidBodyCfg | None = None
    terrain: RigidTerrainCfg = RigidTerrainCfg(
        num_elements_x=41,
        num_elements_y=41,
        element_size=1.0,
        seed=42,
    )
    lidar: LidarCfg = LidarCfg(
        anchor=SensorAnchorCfg(sensor_offset=(0.0, 0.0, 2.0)),
        model="OusterOS1",
        render_pointcloud=False,
    )


@configclass
class PandaLidarSceneCfg(LidarSceneCfg):
    target: BoxRigidBodyCfg | None = None
    robot: ArticulationCfg = FRANKA_PANDA_CFG
    lidar: LidarCfg = LidarCfg(
        anchor=SensorAnchorCfg(sensor_offset=(2.0, 0.0, 1.0)),
        model="OusterOS1",
        render_pointcloud=False,
    )


@configclass
class TerrainScannerSceneCfg(InteractiveSceneCfg):
    terrain: RigidTerrainCfg = RigidTerrainCfg(num_elements_x=5, num_elements_y=5, regenerate_each_episode=True)
    targets: RigidBodyCollectionCfg = RigidBodyCollectionCfg(
        rigid_bodies={"target": BoxRigidBodyCfg(name="test_model.target", size=(0.1, 0.1, 0.1))}
    )
    scanner: HeightScannerCfg = HeightScannerCfg(
        height_field_geometry_name="TerrainGeometry", size=(0.0, 0.0), shape=(1, 1)
    )
    contacts: ContactSensorCfg = ContactSensorCfg(model_name="test_model", body_names=("target",))
    camera: CameraSensorCfg | None = None


@pytest.fixture
def lidar_scene(sim_ctx, request):
    scene = InteractiveScene(request.param, sim_ctx)
    try:
        yield scene
    finally:
        scene.close()


@pytest.fixture(scope="module")
def require_raytrace():
    if not agxSensor.RtConfig.verifyRaytraceSupported():
        pytest.skip("AGX GPU ray tracing is required for lidar data.")


@pytest.mark.parametrize(
    ("lidar_scene", "source_type"),
    [
        (
            LidarSceneCfg(
                lidar=replace(
                    LidarSceneCfg().lidar,
                    anchor=SensorAnchorCfg(
                        source_type=source_type,
                        source_name={"world": None, "body": "target", "observer": "mount"}[source_type],
                        sensor_offset=(0.25, 0, 1),
                        sensor_rotation=(np.pi / 2, (0, 0, 1)),
                    ),
                ),
                target=BoxRigidBodyCfg(
                    class_type=BoxWithLidarMount,
                    name="target",
                    size=(1.0, 2.0, 2.0),
                    motion_control="static",
                    init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(3.0, 0.0, 1.0)),
                ),
            ),
            source_type,
        )
        for source_type in ("world", "body", "observer")
    ],
    indirect=["lidar_scene"],
    ids=["world", "body", "observer"],
)
def test_lidar_attachment_preserves_offset_rotation_and_follows_body(lidar_scene, source_type):
    body = cast(RigidBody, lidar_scene.assets["target"]).body
    lidar = cast(Lidar, lidar_scene.sensors["lidar"])
    frame = lidar.sensor.getFrame()
    assert frame is not None
    position = frame.getTranslate()
    expected = {
        "world": (0.25, 0, 1),
        "body": (3.25, 0, 2),
        "observer": (3.25, 0, 2.5),
    }[source_type]
    np.testing.assert_allclose((position.x(), position.y(), position.z()), expected)
    forward = frame.transformVectorToWorld(agx.Vec3.X_AXIS())
    np.testing.assert_allclose((forward.x(), forward.y(), forward.z()), (0, 1, 0), atol=1e-12)

    body.setPosition(agx.Vec3(4, 0, 1))
    position = frame.getTranslate()
    expected_x = expected[0] if source_type == "world" else expected[0] + 1
    assert position.x() == pytest.approx(expected_x)


@pytest.mark.parametrize(
    ("source_type", "attachment_kind"),
    [("body", "Rigid body"), ("observer", "Observer frame")],
)
def test_lidar_reports_missing_attachment(sim_ctx, source_type, attachment_kind):
    anchor = SensorAnchorCfg(source_type=source_type, source_name="missing")
    cfg = LidarSceneCfg(lidar=replace(LidarSceneCfg().lidar, anchor=anchor))
    scene = None
    try:
        with pytest.raises(RuntimeError, match=f"^{attachment_kind} 'missing' not found in simulation$"):
            scene = InteractiveScene(cfg, sim_ctx)
    finally:
        if scene is not None:
            scene.close()


@pytest.mark.usefixtures("require_raytrace")
@pytest.mark.parametrize(
    "lidar_scene",
    [
        LidarSceneCfg(
            lidar=replace(LidarSceneCfg().lidar, model="OusterOS1", anchor=SensorAnchorCfg(sensor_offset=(0, 0, 1)))
        )
    ],
    indirect=True,
)
def test_lidar_detects_deformable_terrain_and_rigid_body(lidar_scene):
    """Ensure both a deformable terrain and a rigid body is detectable."""
    lidar = cast(Lidar, lidar_scene.sensors["lidar"])
    assert lidar.data is None

    scans = []
    # The rotating model returns sectors per step; collect a complete revolution.
    for _ in range(20):
        lidar_scene.sim.stepForward()
        lidar.update(lidar_scene.sim.getTimeStep())
        points = lidar.data
        if points is not None:
            assert points.ndim == 2 and points.shape[1] == 4
            assert points.dtype == np.float32
            assert np.isfinite(points).all()
            scans.append(points.copy())
    assert scans, "Expected a nonempty point cloud after stepping"
    points = np.concatenate(scans)
    assert np.any(np.isclose(points[:, 0], 2.5, atol=0.02)), "Expected hits on the target's front face"
    assert np.any(np.isclose(points[:, 2], -1, atol=0.02)), "Expected terrain hits one metre below the lidar"


@pytest.mark.usefixtures("require_raytrace")
@pytest.mark.parametrize("lidar_scene", [PandaLidarSceneCfg()], indirect=True)
def test_lidar_detects_panda(lidar_scene):
    """Ensure the Panda robot is detectable."""
    lidar = cast(Lidar, lidar_scene.sensors["lidar"])
    assert lidar.data is None

    scans = []
    for _ in range(20):
        lidar_scene.sim.stepForward()
        lidar.update(lidar_scene.sim.getTimeStep())
        points = lidar.data
        if points is not None:
            assert points.ndim == 2 and points.shape[1] == 4
            assert points.dtype == np.float32
            assert np.isfinite(points).all()
            scans.append(points.copy())
    assert scans, "Expected a nonempty point cloud after stepping"
    points = np.concatenate(scans)
    assert np.any(np.isclose(points[:, 2], -1.0, atol=0.02)), "Expected terrain hits one metre below the lidar"
    # Panda is the only object above the flat terrain. Convert sensor XYZ to world coordinates.
    world_points = points[:, :3] + np.asarray(lidar.cfg.anchor.sensor_offset)
    panda_hits = (world_points[:, 2] > 0.2) & np.all(np.abs(world_points[:, :2]) < 1.0, axis=1)
    assert np.any(panda_hits), "Expected hits on Panda above the terrain near the robot's base"


@pytest.mark.parametrize("lidar_scene", [RigidTerrainLidarSceneCfg()], indirect=True)
def test_lidar_environment_contains_rigid_terrain(lidar_scene):
    lidar = cast(Lidar, lidar_scene.sensors["lidar"])
    terrain = lidar_scene.terrain
    assert terrain is not None
    assert lidar.environment.remove(terrain.geometry), "Rigid terrain height field was not registered"


@pytest.mark.parametrize(
    "lidar_scene", [LidarSceneCfg(camera=CameraSensorCfg(width=4, height=3, show_in_viewer=False))], indirect=True
)
def test_camera_read_preserves_lidar_environment_registration(lidar_scene):
    target = cast(RigidBody, lidar_scene.assets["target"])
    disabled_target = BoxRigidBody(BoxRigidBodyCfg(name="disabled_target", enable_collisions=False))
    lidar = cast(Lidar, lidar_scene.sensors["lidar"])
    disabled_target.add_to_sensor_environment(lidar.environment)
    terrain = cast(DeformableTerrain, lidar_scene.terrain)
    # Leave the terrain in the simulation but exclude it from the sensor environment.
    assert lidar.environment.remove(terrain.terrain)

    camera = lidar_scene.sensors["camera"]
    assert camera.data.shape == (3, 4, 3)

    assert lidar.environment.remove(target.body.getGeometries()[0])
    assert not lidar.environment.remove(disabled_target.body.getGeometries()[0])
    assert not lidar.environment.remove(terrain.terrain)


@pytest.mark.parametrize(
    "camera_cfg", [None, CameraSensorCfg(width=4, height=3, show_in_viewer=False)], ids=["no-camera", "camera"]
)
def test_scene_registers_geometry_only_when_a_native_sensor_needs_it(sim_ctx, camera_cfg):
    scene = InteractiveScene(TerrainScannerSceneCfg(camera=camera_cfg), sim_ctx)
    try:
        assert agxSensor.Environment.get(scene.sim) is None
        scene.reset()
        assert scene.sensors["scanner"].data.shape == (1, 1)
        assert scene.sensors["contacts"].data.shape == (1, 3)
        assert agxSensor.Environment.get(scene.sim) is None

        if camera_cfg is not None:
            assert scene.sensors["camera"].data.shape == (3, 4, 3)
            environment = agxSensor.Environment.get(scene.sim)
            assert environment is not None
            geometry = scene.rigid_body_collections["targets"].bodies["target"].getGeometries()[0]
            assert environment.remove(geometry)
            terrain = scene.terrain
            assert terrain is not None
            assert environment.remove(terrain.geometry)
            scene.reset()
            assert not environment.remove(terrain.geometry)
    finally:
        scene.close()


def _scan_rigid_terrain(lidar, sim_ctx):
    returns = []
    # Allow a full second of simulation for the rotating lidar to scan.
    for _ in range(int(np.ceil(1.0 / sim_ctx.dt))):
        sim_ctx.step()
        lidar.update(sim_ctx.dt)
        points = lidar.data
        if points is not None:
            returns.append(points.copy())

    assert returns, "Lidar produced no returns from the rigid terrain height field."
    return np.concatenate(returns)


@pytest.mark.usefixtures("require_raytrace")
@pytest.mark.parametrize("lidar_scene", [RigidTerrainLidarSceneCfg()], indirect=True)
def test_lidar_detects_rigid_terrain(lidar_scene, sim_ctx):
    """Ensure a rigid terrain is detectable."""
    lidar = cast(Lidar, lidar_scene.sensors["lidar"])
    assert lidar.data is None
    points = _scan_rigid_terrain(lidar, sim_ctx)
    assert points.shape[1] == 4
    assert np.isfinite(points).all()
    # XYZ is relative to the unrotated sensor, two metres above z=0.
    assert points[:, 2] == pytest.approx(-2.0, abs=1e-3)
    assert np.all(np.abs(points[:, :2]) <= 20.0 + 1e-3)


@pytest.mark.usefixtures("require_raytrace")
def test_lidar_detects_regenerated_rigid_terrain(sim_ctx, tmp_path):
    heightfield_file = tmp_path / "heightfield.npz"
    cfg = RigidTerrainLidarSceneCfg()
    cfg.terrain.heightfield = NpzHeightfieldCfg(filename=str(heightfield_file))
    cfg.terrain.regenerate_each_episode = True
    resolution = (cfg.terrain.num_elements_x, cfg.terrain.num_elements_y)
    extent = np.array([-20.0, 20.0, -20.0, 20.0])
    np.savez(heightfield_file, heights=np.zeros(resolution), extent=extent)

    scene = InteractiveScene(cfg, sim_ctx)
    try:
        lidar = cast(Lidar, scene.sensors["lidar"])
        initial_points = _scan_rigid_terrain(lidar, sim_ctx)
        np.testing.assert_allclose(initial_points[:, 2], -2.0, atol=1e-3, rtol=0)

        # Raise only the height-field vertices. The geometry and lidar poses stay fixed.
        np.savez(heightfield_file, heights=np.ones(resolution), extent=extent)
        scene.reset()
        terrain = scene.terrain
        assert terrain is not None
        assert terrain.height_field.getHeight(0, 0) == pytest.approx(1.0)

        regenerated_points = _scan_rigid_terrain(lidar, sim_ctx)
        np.testing.assert_allclose(regenerated_points[:, 2], -1.0, atol=1e-3, rtol=0)
    finally:
        scene.close()


@pytest.mark.parametrize("source_type", ["world", "observer"])
def test_lidar_creates_frame_from_anchor(simulation, source_type):
    sensor_offset = (0.9, 0.74, 1.4)
    sensor_rotation = (0.7, (0, 1, 0))
    anchor_cfg = SensorAnchorCfg(
        source_type=source_type,
        sensor_offset=sensor_offset,
        sensor_rotation=sensor_rotation,
    )
    expected_transform = agx.AffineMatrix4x4(agx.Quat(0.7, agx.Vec3(0, 1, 0)), agx.Vec3(*sensor_offset))
    if source_type == "observer":
        anchor_cfg.source_name = "lidar_mount"
        body = agx.RigidBody("lidar_body")
        simulation.add(body)
        mount_transform = agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3(0, 0, 1)), agx.Vec3(1, 2, 3))
        mount = agx.ObserverFrame(anchor_cfg.source_name, body, mount_transform)
        simulation.add(mount)
        expected_transform = expected_transform * mount_transform

    with CleanupStack() as cleanup:
        lidar = Lidar(LidarCfg(anchor=anchor_cfg, render_pointcloud=False))
        cleanup.callback(lidar.close)
        frame = lidar.sensor.getFrame()
        assert frame is not None
        assert agx.equivalent(frame.getMatrix(), expected_transform)
