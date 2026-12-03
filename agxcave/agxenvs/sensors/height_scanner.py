from __future__ import annotations

from typing import TYPE_CHECKING, cast
from scipy.interpolate import RegularGridInterpolator

import numpy as np

import agx
import agxCollide
import agxSDK
import agxUtil
import agxRender
from agxPythonModules.agxRender.environment import simulation
from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array

from agxcave.agxenvs.sensors.sensor import Sensor

if TYPE_CHECKING:
    from .height_scanner_cfg import HeightScannerCfg


class HeightScanner(Sensor):
    """
    Sensor that samples terrain heights on a regular grid around a frame.
    """

    _instance_counter = 0

    cfg: HeightScannerCfg

    def __init__(self, cfg: HeightScannerCfg):
        self._instance_id = HeightScanner._instance_counter
        HeightScanner._instance_counter += 1

        super().__init__(cfg)

        self.observer_frame: agx.ObserverFrame = self._create_scanner_frame()
        self._grid_points = self._setup_grid()
        self.debug_vis: bool = self.cfg.debug_vis

        # If to calculate heights relative some frame
        if cfg.relative_heights_frame_name:
            self._relative_heights_frame = self._find_observerframe(cfg.relative_heights_frame_name)
        else:
            self._relative_heights_frame = None

        height_field_geometry, self._height_field = self._resolve_height_field()
        self._terrain_heights = self._read_terrain_heights()
        self._interpolator = self._create_interpolator(height_field_geometry)
        self._data = np.zeros(cfg.shape, dtype=np.float64)

    def _initialize_impl(self) -> None:
        return

    @property
    def data(self) -> np.ndarray:
        self._update_outdated_buffers()
        return self._data

    def _update_buffers_impl(self) -> None:
        if self.cfg.update_terrain_heights_every == "step" and self.cfg.height_read_mode == "snapshot":
            self._refresh_terrain_heights()

        yaw = self.yaw_from_xy_projection(self.observer_frame)
        position = self.observer_frame.getPosition()

        grid_points = self.grid_points_world(yaw, position)
        heights = self.scan_cached_heights(grid_points)

        if self.debug_vis:
            self._debug_grid(heights, grid_points)

        self._data = heights

    def reset(self) -> None:
        super().reset()
        # Reset events may query geometry directly before the first timed sample.
        self._refresh_terrain_heights()

    def grid_points_world(self, yaw: float, position: agx.Vec3) -> np.ndarray:
        R = self._rotmat(yaw)
        return self._grid_points @ R.T + np.array([position.x(), position.y()])

    def scan_cached_heights(self, grid_points: np.ndarray) -> np.ndarray:
        """
        Interpolate terrain at world XY points into a grid of cfg.shape.

        Applies the configured relative-height adjustment without refreshing the
        snapshot cache or sensor buffers. Live mode reacquires native heights
        for this query. Use data for a timed sensor reading, or
        get_height_from_point for a single world height with lazy buffer updates.
        Reset events use this helper to query terrain before the episode starts.
        """

        heights = self._interpolate_heights(grid_points)
        height_map = heights.reshape(self.cfg.shape)

        # Possibly adjust heights using height of reference frame
        if self._relative_heights_frame is not None:
            obs_frame_height = self._relative_heights_frame.getPosition().z()
            obs_frame_height += self.cfg.heights_offset
            height_map = height_map - obs_frame_height

        return height_map

    def get_height_from_point(self, point: np.ndarray) -> float:
        """
        Interpolate a point using the sampled snapshot or current native live heights.
        """
        self._update_outdated_buffers()
        xy = point[..., :2]
        height = self._interpolate_heights(xy)
        return float(height.squeeze())

    def scale_heights(
        self,
        heights: np.ndarray,
        v_offset: float = 0.0,
        rng_low: float = 0.0,
        rng_high: float = 1.0,
    ) -> np.ndarray:
        """
        Shift, clip to cfg.height_range, then scale to (rng_low, rng_high)
        """
        shifted = heights - v_offset
        lo, hi = self.cfg.height_range
        clipped = np.clip(shifted, lo, hi)
        return np.interp(clipped, (lo, hi), (rng_low, rng_high))

    @staticmethod
    def yaw_from_xy_projection(
        frame: agx.Frame | agx.ObserverFrame,
        eps: float = 1e-12,
    ) -> float:
        """
        Yaw from projecting local X and Y onto the world XY plane and using the 2D polar
        decomposition angle: theta = atan2(c - b, a + d).
        See page 3: https://www.cs.cornell.edu/courses/cs4620/2014fa/lectures/polarnotes.pdf
        """
        # Local axes in world coords
        xw = frame.transformVectorToWorld(agx.Vec3(1, 0, 0))
        yw = frame.transformVectorToWorld(agx.Vec3(0, 1, 0))

        a, c = xw.x(), xw.y()  # column 0 (X)
        b, d = yw.x(), yw.y()  # column 1 (Y)

        # Degeneracy guard if both projections are close to 0, then yaw is ill-posed.
        # Can this even happen?
        if (a * a + c * c) + (b * b + d * d) < eps:
            raise RuntimeError("Yaw undefined: XY projections near zero.")

        s = c - b
        c = a + d
        yaw = np.arctan2(s, c)
        return HeightScanner.wrap_to_pi(yaw)

    @staticmethod
    def wrap_to_pi(a: float) -> float:
        return (a + np.pi) % (2 * np.pi) - np.pi

    def _resolve_height_field(self) -> tuple[agxCollide.Geometry, agxCollide.HeightField]:
        geometry: agxCollide.Geometry | None = simulation().getGeometry(self.cfg.height_field_geometry_name)
        if geometry is None:
            raise RuntimeError(
                "HeightScanner could not find heightfield geometry "
                f"{self.cfg.height_field_geometry_name!r} in the simulation."
            )

        height_fields: list[agxCollide.HeightField] = []
        for shape in geometry.getShapes():
            height_field = shape.asHeightField()
            if height_field is not None:
                height_fields.append(height_field)

        if not height_fields:
            raise RuntimeError(
                "HeightScanner geometry "
                f"{self.cfg.height_field_geometry_name!r} does not contain an agxCollide.HeightField."
            )
        if len(height_fields) > 1:
            raise RuntimeError(
                f"HeightScanner geometry {self.cfg.height_field_geometry_name!r} contains multiple height fields."
            )
        return geometry, height_fields[0]

    def _create_scanner_frame(self) -> agx.ObserverFrame:
        cfg = self.cfg
        sim = simulation()

        name = cfg.name or f"height_scanner_frame_{self._instance_id}"
        angle, axis = self.cfg.origin_rotation
        origin_to_scanner = agx.AffineMatrix4x4(agx.Quat(angle, agx.Vec3(*axis)), agx.Vec3(*self.cfg.origin_offset))

        match cfg.origin_type:
            case "observer":
                assert cfg.origin_name is not None
                source_observer = self._find_observerframe(cfg.origin_name)
                ref_body: agx.RigidBody | None = source_observer.getRigidBody()
                body_to_origin: agx.AffineMatrix4x4 = source_observer.getLocalTransform()

                return self._add_observer_frame(
                    name=name,
                    ref_body=ref_body,
                    local_transform=origin_to_scanner * body_to_origin,
                )

            case "body":
                assert cfg.origin_name is not None
                ref_body: agx.RigidBody | None = sim.getRigidBody(cfg.origin_name)
                if ref_body is None:
                    raise RuntimeError(f"Rigid body {cfg.origin_name!r} not found in simulation.")

                return self._add_observer_frame(
                    name=name,
                    ref_body=ref_body,
                    local_transform=origin_to_scanner,
                )

            case "world":
                return self._add_observer_frame(
                    name=name,
                    ref_body=None,
                    local_transform=origin_to_scanner,
                )

            case _:
                raise RuntimeError(f"Unsupported HeightScanner origin type: {cfg.origin_type!r}.")

    @staticmethod
    def _add_observer_frame(
        name: str,
        ref_body: agx.RigidBody | None,
        local_transform: agx.AffineMatrix4x4,
    ) -> agx.ObserverFrame:
        if ref_body is None:
            observer = agx.ObserverFrame()
            observer.setName(name)
            observer.setLocalTransform(local_transform)
        else:
            observer = agx.ObserverFrame(name, ref_body, local_transform)

        simulation().add(observer)
        return observer

    def _find_observerframe(self, frame_name: str) -> agx.ObserverFrame:
        frame: agx.ObserverFrame | None = simulation().getObserverFrame(frame_name)
        if frame is None:
            raise RuntimeError(f"ObserverFrame '{frame_name}' not found")
        return frame

    def _create_interpolator(
        self,
        height_field_geometry: agxCollide.Geometry,
    ) -> RegularGridInterpolator:
        rx, ry = self._terrain_heights.shape
        height_field_size = cast(agx.Vec2, self._height_field.getSize())
        sx, sy = height_field_size.x(), height_field_size.y()
        position = cast(agx.Vec3, height_field_geometry.getPosition())
        px, py = position.x(), position.y()
        x0 = px + np.linspace(-sx / 2.0, sx / 2.0, rx, dtype=np.float64)
        y0 = py + np.linspace(-sy / 2.0, sy / 2.0, ry, dtype=np.float64)

        return RegularGridInterpolator(
            (x0, y0),
            self._terrain_heights,
            bounds_error=self.cfg.bounds_error,
            # SciPy supports None for extrapolation; its installed constructor
            # annotation only lists float. Keep the documented runtime value.
            fill_value=cast(float, self.cfg.fill_value),
        )

    def _interpolate_heights(self, points: np.ndarray) -> np.ndarray:
        if self.cfg.height_read_mode == "live":
            # Reacquire before every interpolation: native updates may replace
            # vertex storage. Physics/reset must not run concurrently with this
            # synchronous read. Only interpolated results enter sensor buffers.
            self._refresh_terrain_heights()
        return self._interpolator(points)

    def _refresh_terrain_heights(self) -> None:
        self._terrain_heights = self._read_terrain_heights()
        self._interpolator.values = self._terrain_heights

    def _read_terrain_heights(self) -> np.ndarray:
        if self.cfg.height_read_mode == "live":
            return self._height_field_view(self._height_field)
        return self._height_field_heights(self._height_field)

    @staticmethod
    def _height_field_heights(
        height_field: agxCollide.HeightField,
    ) -> np.ndarray:
        return HeightScanner._height_field_view(height_field).copy()

    @staticmethod
    def _height_field_view(height_field: agxCollide.HeightField) -> np.ndarray:
        """Borrow native storage for immediate synchronous interpolation only."""
        nx = height_field.getResolutionX()
        ny = height_field.getResolutionY()

        vertices = height_field.getMeshData().getVertices()
        vertex_array = wrap_vector_as_numpy_array(vertices, np.float64)

        # AGX stores vertex (x, y) at x + y * resolutionX.
        # Vec3 occupies four scalar columns because of alignment.
        return vertex_array[:, 2].reshape(ny, nx).T

    def _setup_grid(self) -> np.ndarray:
        half_x = self.cfg.size[0] / 2
        half_y = self.cfg.size[1] / 2
        nx, ny = self.cfg.shape
        offset_x, offset_y = self.cfg.offset
        x = offset_x + np.linspace(half_x, -half_x, nx)
        y = offset_y + np.linspace(half_y, -half_y, ny)
        return np.array(np.meshgrid(x, y)).T.reshape(-1, 2)

    @staticmethod
    def _rotmat(theta: float) -> np.ndarray:
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])

    def _debug_grid_name(self) -> str:
        return f"height_scanner_debug_grid_{self._instance_id}"

    def _debug_grid(
        self,
        heights: np.ndarray,
        grid_points: np.ndarray,
        sphere_radius: float = 0.1,
    ) -> None:
        heights = heights.ravel()

        grid_name = self._debug_grid_name()
        assembly = simulation().getAssembly(grid_name)

        # Update position if assembly exists
        if assembly is not None:
            for i, rb in enumerate(assembly.getRigidBodies()):
                rb.setPosition(grid_points[i, 0], grid_points[i, 1], heights[i])
            return

        # create assemblu of spheres for debug purposes.
        assembly = agxSDK.Assembly()
        assembly.setName(grid_name)

        for p, h in zip(grid_points, heights):
            rb = agx.RigidBody()
            rb.add(agxCollide.Geometry(agxCollide.Sphere(sphere_radius)))
            rb.setPosition(p[0], p[1], h)
            rb.setMotionControl(agx.RigidBody.STATIC)
            assembly.add(rb)
            agxUtil.setEnableCollisions(rb, False)

        simulation().add(assembly)
        agxRender.createVisual(assembly)
        for body in assembly.getRigidBodies():
            for geometry in body.getGeometries():
                agxRender.setBaseColor(agxRender.findVisual(geometry), agx.Vec4f(1.0, 0.0, 0.0, 1.0))
