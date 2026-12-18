from __future__ import annotations

from itertools import count
from typing import TYPE_CHECKING, override

import agxRender
import agxSensor
import numpy as np

from agxPythonModules.agxRender.environment import simulation
from agxPythonModules.utils.numpy_utils import create_numpy_array

from .sensor import Sensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from .lidar_cfg import LidarCfg

_generate_output_id = count(start=1)


class Lidar(Sensor):
    """
    Lidar sensor.
    """

    cfg: LidarCfg

    def __init__(self, cfg: LidarCfg):
        super().__init__(cfg)

        self._data: np.ndarray | None = None

    @override
    def _initialize_impl(self) -> None:
        self.sensor = self._create_lidar()
        self._environment = agxSensor.Environment.getOrCreate(simulation())
        self._environment.add(self.sensor)

        output = agxSensor.RtOutputVec4f()
        output.add(agxSensor.RtOutput.XYZ_VEC3_F32)
        output.add(agxSensor.RtOutput.INTENSITY_F32)
        self.sensor.getOutputHandler().add(next(_generate_output_id), output)
        self.output = output

        if self.cfg.render_pointcloud:
            self._renderer = agxRender.addLidarVisualization(self.sensor)

    @override
    def attach_scene_geometry(self, register_geometry: Callable[[agxSensor.Environment], None]) -> None:
        register_geometry(self._environment)

    @property
    @override
    def data(self) -> np.ndarray | None:
        self._update_outdated_buffers()
        return self._data

    @override
    def _update_buffers_impl(self) -> None:
        view = self.output.view()
        # handle the case of no point returns
        if (n_returns := view.size()) == 0:
            self._data = None
            return

        # efficient way to create np array from data pointed at by swig obj pointer.
        # Own the sample: AGX may overwrite the output memory on later steps.
        self._data = create_numpy_array(view.begin().ptr(), (n_returns, 4), np.float32).copy()

    def _create_lidar(self) -> agxSensor.Lidar:
        anchor = self.cfg.anchor.class_type(self.cfg.anchor)
        frame = anchor.observer_frame.getFrame()
        model = self._resolve_model()
        return agxSensor.Lidar(frame, model)

    def _resolve_model(self) -> agxSensor.LidarModel:
        try:
            model_cls = getattr(agxSensor, f"LidarModel{self.cfg.model}")
        except AttributeError as e:
            raise ValueError(f"Unknown lidar model {self.cfg.model}") from e
        return model_cls()
