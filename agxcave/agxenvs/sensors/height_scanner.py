# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

from typing import TYPE_CHECKING
from scipy.interpolate import RegularGridInterpolator

import numpy as np

import agx
import agxCollide
import agxSDK
import agxUtil
import agxOSG
import agxRender
import agxTerrain
from agxPythonModules.utils.environment import simulation, root
from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array

from agxcave.agxenvs.sensors.sensor import Sensor

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.interactive_scene import InteractiveScene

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
        self._scene: InteractiveScene | None = None
        super().__init__(cfg)
        self._observer_frame: agx.ObserverFrame | None = (
            self._find_observerframe(cfg.frame_name) if cfg.frame_name is not None else None
        )
        self._grid_points = self._setup_grid()
        self._interpolator: RegularGridInterpolator | None = None
        self._terrain = None
        self._terrain_heights: np.ndarray | None = None
        self._debug_vis: bool = self.cfg.debug_vis

        # If to calculate heights relative some frame
        if cfg.relative_heights_frame_name:
            # Find that frame
            self._relative_heights_frame = self._find_observerframe(cfg.relative_heights_frame_name)
        else:
            self._relative_heights_frame = None

    def bind_scene(self, scene: InteractiveScene) -> None:
        self._scene = scene
        self._terrain = None
        self._terrain_heights = None
        self._interpolator = None

    def _initialize_impl(self) -> None:
        return

    @property
    def data(self) -> np.ndarray:
        if self._observer_frame is None or self._grid_points is None or self.cfg.shape is None:
            raise RuntimeError("HeightScanner.data requires frame_name, size, and shape in HeightScannerCfg.")

        if self.cfg.update_terrain_heights_every == "step":
            self._terrain_heights = None
            self.interpolator.values = self.terrain_heights

        yaw = self.yaw_from_xy_projection(self.observer_frame)

        heights, grid_points = self.scan_heights(yaw, self.observer_frame.getPosition())

        if self.debug_vis:
            self.debug_grid(heights, grid_points)

        return heights

    @property
    def terrain(self):
        if self._terrain is None:
            if self._scene is not None and self._scene.terrain is not None:
                self._terrain = self._scene.terrain
            else:
                terrains = agxTerrain.Terrain.findAll(simulation())
                if not terrains:
                    raise RuntimeError("No terrain found in simulation")
                self._terrain = terrains[0]
        return self._terrain

    @property
    def terrain_heights(self):
        if self._terrain_heights is None:
            terrain = self.terrain
            if isinstance(terrain, agxTerrain.Terrain):
                self._terrain_heights = self._agx_terrain_heights(terrain)
            else:
                wrapped_terrain = getattr(terrain, "terrain", None)
                if isinstance(wrapped_terrain, agxTerrain.Terrain):
                    self._terrain_heights = self._agx_terrain_heights(wrapped_terrain)
                else:
                    self._terrain_heights = self._height_field_heights(terrain.height_field, self.terrain_resolution)
        return self._terrain_heights

    @property
    def observer_frame(self):
        if self._observer_frame is None:
            raise RuntimeError("HeightScanner observer_frame requested, but frame_name is not configured.")
        return self._observer_frame

    def _find_observerframe(self, frame_name: str) -> agx.ObserverFrame:
        frame: agx.ObserverFrame | None = simulation().getObserverFrame(frame_name)  # type: ignore
        if frame is None:
            raise RuntimeError(f"ObserverFrame '{frame_name}' not found")
        return frame

    @property
    def interpolator(self):
        if self._interpolator is None:
            sx, sy = self.terrain_size
            rx, ry = self.terrain_resolution
            px, py = self.terrain_position_xy
            x0 = px + np.linspace(-sx / 2.0, sx / 2.0, rx, dtype=np.float64)
            y0 = py + np.linspace(-sy / 2.0, sy / 2.0, ry, dtype=np.float64)

            self._interpolator = RegularGridInterpolator(
                (x0, y0),
                self.terrain_heights,
                bounds_error=self.cfg.bounds_error,
                fill_value=self.cfg.fill_value,
            )
        elif self._interpolator.values is None:
            self._interpolator.values = self.terrain_heights

        return self._interpolator

    def reset(self) -> None:
        if self.cfg.update_terrain_heights_every == "reset":
            self._terrain_heights = None
            if self._interpolator is not None:
                self._interpolator.values = None

    @property
    def terrain_position_xy(self) -> np.ndarray:
        terrain = self.terrain
        if hasattr(terrain, "position_xy"):
            return np.asarray(terrain.position_xy, dtype=np.float64)

        position = terrain.getPosition()
        return np.array([position.x(), position.y()], dtype=np.float64)

    @property
    def terrain_resolution(self) -> tuple[int, int]:
        terrain = self.terrain
        if hasattr(terrain, "resolution"):
            return terrain.resolution
        return terrain.getResolutionX(), terrain.getResolutionY()

    @property
    def terrain_size(self) -> tuple[float, float]:
        terrain = self.terrain
        if hasattr(terrain, "size"):
            return terrain.size
        size = terrain.getSize()
        return size.x(), size.y()

    @property
    def debug_vis(self) -> bool:
        return self._debug_vis

    @debug_vis.setter
    def debug_vis(self, enable: bool) -> None:
        self._debug_vis = enable

    @staticmethod
    def wrap_to_pi(a: float) -> float:
        return (a + np.pi) % (2 * np.pi) - np.pi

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

    def scan_heights(self, yaw: float, translate: agx.Vec3) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample the terrain at the rotated and translated grid points
        """
        if self._grid_points is None or self.cfg.shape is None:
            raise RuntimeError("HeightScanner.scan_heights requires size and shape in HeightScannerCfg.")

        R = self._rotmat(yaw)
        xy = (self._grid_points @ R.T) + np.array([translate.x(), translate.y()])
        heights = self.interpolator(xy)
        height_map = heights.reshape(self.cfg.shape)

        # Possibly adjust heights using height of reference frame
        if self._relative_heights_frame is not None:
            obs_frame_height = self._relative_heights_frame.getPosition().z()
            # Add offset
            obs_frame_height += self.cfg.heights_offset
            # Adjust heights
            height_map = height_map - obs_frame_height

        return height_map, xy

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

    def get_height_from_point(self, point: np.ndarray) -> float:
        """
        Interpolate height at 2D point.
        """
        xy = point[..., :2]
        height = self.interpolator(xy)
        return float(height.squeeze())

    def _setup_grid(self):
        if self.cfg.size is None or self.cfg.shape is None:
            return None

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

    def debug_grid(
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
        assembly.setName(grid_name)  # type: ignore

        for p, h in zip(grid_points, heights):
            rb = agx.RigidBody()
            rb.add(agxCollide.Geometry(agxCollide.Sphere(sphere_radius)))
            rb.setPosition(p[0], p[1], h)
            rb.setMotionControl(agx.RigidBody.STATIC)
            assembly.add(rb)
            agxUtil.setEnableCollisions(rb, False)

        simulation().add(assembly)
        if root() is not None:
            vis = agxOSG.createVisual(assembly, root())
            agxOSG.setDiffuseColor(vis, agxRender.Color.Red())

    @staticmethod
    def _agx_terrain_heights(terrain: agxTerrain.Terrain) -> np.ndarray:
        heights_vec = terrain.getResizedHeightField(1, 1)
        sx, sy = terrain.getResolutionX(), terrain.getResolutionY()  # type: ignore
        np_heights = wrap_vector_as_numpy_array(heights_vec, float).reshape((sx, sy), order="F")
        return np_heights.copy()

    @staticmethod
    def _height_field_heights(
        height_field: agxCollide.HeightField,
        resolution: tuple[int, int],
    ) -> np.ndarray:
        for getter_name in ("getHeights", "getHeightField"):
            get_heights = getattr(height_field, getter_name, None)
            if get_heights is None:
                continue

            heights_vec = get_heights()
            try:
                np_heights = wrap_vector_as_numpy_array(heights_vec, float).reshape(resolution, order="F")
            except Exception:
                continue
            return np_heights.copy()

        get_height = getattr(height_field, "getHeight", None)
        if get_height is None:
            raise RuntimeError("HeightField does not expose getHeight(i, j); HeightScanner cannot sample it.")

        nx, ny = resolution
        heights = np.empty((nx, ny), dtype=np.float64)
        for i in range(nx):
            for j in range(ny):
                heights[i, j] = float(get_height(i, j))
        return heights
