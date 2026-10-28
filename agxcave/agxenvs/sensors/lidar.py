# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from itertools import count
import numpy as np

import agx
import agxOSG
import agxSensor
import agxTerrain
from agxPythonModules.utils.environment import simulation, root
from agxPythonModules.utils.numpy_utils import create_numpy_array


from agxcave.agxenvs.sensors.sensor import Sensor

if TYPE_CHECKING:
    from .lidar_cfg import LidarCfg

_generate_output_id = count(start=1)


class Lidar(Sensor):
    """
    Lidar sensor.
    """

    cfg: LidarCfg

    def __init__(self, cfg: LidarCfg):
        super().__init__(cfg)

        self._sensor: None | agxSensor.Lidar = None
        self._environment: None | agxSensor.Environment = None
        self._renderer: None | agxOSG.LidarOutputRenderer = None
        self._output: None | agxSensor.RtOutputVec4f = None
        self._data: np.ndarray | None = None

    def _initialize_impl(self) -> None:
        return

    @property
    def data(self) -> np.ndarray | None:
        self._update_outdated_buffers()
        return self._data

    def _update_buffers_impl(self) -> None:
        if self._renderer is None and self.cfg.render_pointcloud:
            self._start_rendering()

        view = self.output.view()
        # handle the case of no point returns
        if (n_returns := view.size()) == 0:
            self._data = None
            return

        # efficient way to create np array from data pointed at by swig obj pointer.
        # Own the sample: AGX may overwrite the output memory on later steps.
        self._data = create_numpy_array(view.begin().ptr(), (n_returns, 4), np.float32).copy()

    @property
    def sensor(self) -> agxSensor.Lidar:
        if self._sensor is None:
            self._sensor = self._create_lidar()
            self.environment.add(self._sensor)
        return self._sensor

    @property
    def output(self) -> agxSensor.RtOutputVec4f:
        if self._output is None:
            output = agxSensor.RtOutputVec4f()
            output.add(agxSensor.RtOutput.XYZ_VEC3_F32)
            output.add(agxSensor.RtOutput.INTENSITY_F32)
            self.sensor.getOutputHandler().add(next(_generate_output_id), output)
            self._output = output
        return self._output

    @property
    def environment(self) -> agxSensor.Environment:
        if self._environment is None:
            env = agxSensor.Environment.getOrCreate(simulation())
            # add terrain to the sensor environment
            terrains = agxTerrain.Terrain.findAll(simulation())
            terrain: agxTerrain.Terrain = terrains[0]
            env.add(terrain)
            # then add all the rigid bodies in the simulation
            for rb in simulation().getRigidBodies():
                env.add(rb)
            self._environment = env
            assert self._environment is not None
        return self._environment

    def _start_rendering(self):
        renderer = agxOSG.LidarOutputRenderer(self.sensor)
        root().addChild(renderer)
        self._renderer = renderer

    def _create_lidar(self) -> agxSensor.Lidar:
        cfg = self.cfg
        sim = simulation()

        # relative transform (angle-axis and translation)
        angle, axis = cfg.origin_rotation
        q = agx.Quat(angle, agx.Vec3(*axis))
        T_rel = agx.AffineMatrix4x4(q, agx.Vec3(*cfg.origin_offset))

        def _make_observer(
            name: str, ref_body: agx.RigidBody | None, T_local: agx.AffineMatrix4x4
        ) -> agx.ObserverFrame:
            of = agx.ObserverFrame(name, ref_body, T_local) if ref_body else agx.ObserverFrame()
            if ref_body is None:
                of.setName(name)
                of.setLocalTransform(T_local)
            sim.add(of)
            return of

        if self.cfg.origin_type == "observer":
            src = sim.getObserverFrame(cast(str, cfg.origin_name))
            if src is None:
                raise RuntimeError(f"Observer frame: {cfg.origin_name} not in simulation")
            ref_body = src.getRigidBody()
            # Transformation from origin body to reference frame
            T_body_to_ref = src.getLocalTransform()
            lidar_observer = _make_observer(cfg.name, ref_body, T_rel * T_body_to_ref)
            sim.add(lidar_observer)

        elif self.cfg.origin_type == "body":
            ref_body = sim.getRigidBody(cast(str, cfg.origin_name))
            if ref_body is None:
                raise RuntimeError(f"Rigid body: {cfg.origin_name} not in simulation")
            lidar_observer = agx.ObserverFrame(cfg.name, ref_body, T_rel)

        elif self.cfg.origin_type == "world":
            lidar_observer = _make_observer(cfg.name, None, T_rel)

        else:
            raise RuntimeError(f"Unsupported origin type: {cfg.origin_type}")

        if cfg.debug_vis:
            agxOSG.createVisual(lidar_observer, root(), 0.2)

        frame = lidar_observer.getFrame()
        model = self._resolve_model()
        return agxSensor.Lidar(frame, model)

    def _resolve_model(self) -> agxSensor.LidarModel:
        try:
            model_cls = getattr(agxSensor, f"LidarModel{self.cfg.model}")
        except AttributeError as e:
            raise ValueError(f"Unknown lidar model {self.cfg.model}") from e
        return model_cls()
