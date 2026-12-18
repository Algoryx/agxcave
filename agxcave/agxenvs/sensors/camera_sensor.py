from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

import agx
import agxRender
import agxSensor
import numpy as np
from agxPythonModules.agxRender.environment import simulation

from .sensor import Sensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from .camera_sensor_cfg import CameraSensorCfg


class CameraSensor(Sensor):
    """Capture images from a camera placed relative to a sensor anchor.

    - RGB images have shape ``(H, W, 3)`` and dtype ``uint8``
    - Depth images have shape ``(H, W)`` and dtype ``float32``.
    """

    cfg: CameraSensorCfg
    camera: agxSensor.Camera

    def __init__(self, cfg: CameraSensorCfg):
        super().__init__(cfg)
        self._output: agxSensor.ICameraOutput | None = None
        self._preview = None
        self._initial_frame_renderer: Callable[[], None] | None = None
        self._register_scene_geometry: Callable[[agxSensor.Environment], None] | None = None

        self._zero_rgb = np.zeros((cfg.height, cfg.width, 3), np.uint8)
        self._zero_depth = np.zeros((cfg.height, cfg.width), np.float32)
        self._latest_frame = (self._zero_depth if cfg.depth_camera else self._zero_rgb).copy()

    def _initialize_impl(self):
        # Creating a camera is deferred until first access so scenes without camera
        # observations do not initialize the renderer camera backend.
        pass

    @override
    def attach_scene_geometry(self, register_geometry: Callable[[agxSensor.Environment], None]) -> None:
        self._register_scene_geometry = register_geometry

    def _ensure_camera_created(self) -> agxSensor.ICameraOutput:
        """Return the camera output, creating the native camera on first use."""
        if self._output is not None:
            return self._output

        sim = simulation()
        anchor = self.cfg.anchor.class_type(self.cfg.anchor)
        frame = anchor.observer_frame.getFrame()
        agxRender.registerCameraSensorBackend()

        resolution = agx.Vec2i(self.cfg.width, self.cfg.height)
        sensor_width = 6.4e-3
        sensor_height = sensor_width * self.cfg.height / self.cfg.width
        focal_length = sensor_height / (2.0 * math.tan(math.radians(self.cfg.fovy) / 2.0))
        model = agxSensor.CameraModel(
            agxSensor.CameraLensSingleElement(focal_length, 2.8, self.cfg.near),
            agxSensor.CameraCMOSSensor(agx.Vec2(sensor_width, sensor_height), resolution),
        )
        self.camera = agxSensor.Camera(frame, model)

        environment = agxSensor.Environment.getOrCreate(sim)
        if self._register_scene_geometry is not None:
            self._register_scene_geometry(environment)
            self._register_scene_geometry = None
        environment.add(self.camera)

        if self.cfg.depth_camera:
            output = agxSensor.CameraDepthOutput()
            output.setChannelType(agxSensor.CameraDepthOutput.F32)
        else:
            output = agxSensor.CameraColorOutput()
            output.setChannelType(agxSensor.CameraColorOutput.U8)
            output.setChannelCount(3)
            output.setColorMappingMatrix(agxSensor.CameraColorOutput.makeRGBColorMappingMatrix())
        output.setResolution(resolution)
        output.setConstantCapture(
            1.0 / self.cfg.update_period if self.cfg.update_period > 0.0 else 1.0 / sim.getTimeStep()
        )
        self.camera.getOutputHandler().add(1, output)
        self._output = output

        if self.cfg.show_in_viewer:
            position = agx.Vec2f(0.0, 0.7)
            size = agx.Vec2f(0.3, 0.3)
            self._preview = (
                agxRender.addDepthCameraPreview(output, position, size, True, self.cfg.far)
                if self.cfg.depth_camera
                else agxRender.addColorCameraPreview(output, position, size)
            )

        return output

    @property
    def data(self) -> np.ndarray:
        """Return the cached frame, sampling once on first access after reset.

        update_period controls buffer sampling, not rendering. A fresh image
        is only available when the simulation has rendered the camera.
        """
        if self._initial_frame_renderer is not None:
            render = self._initial_frame_renderer
            self._capture_initial_frame(render)
            self._initial_frame_renderer = None
            self._mark_buffers_updated()
        self._update_outdated_buffers()
        return self._latest_frame

    def _update_buffers_impl(self) -> None:
        # AGX may reuse its image memory between renders. Own the cached sample.
        self._latest_frame = self._read_frame().copy()

    def reset(self) -> None:
        super().reset()
        self._initial_frame_renderer = None
        self._latest_frame = (self._zero_depth if self.cfg.depth_camera else self._zero_rgb).copy()

    def prepare_initial_observation(self, render: Callable[[], None]) -> None:
        """Request a fresh reset image on first use, leaving unused cameras lazy."""
        self._initial_frame_renderer = render

    def _capture_initial_frame(self, render: Callable[[], None]) -> None:
        """Capture a fresh post-reset frame without advancing physics."""

        if not agxRender.getRuntimeFoundationStatus().renderContextReady:
            raise RuntimeError(
                "Camera requires an active agxRender session; enable rendering before capturing the initial camera frame."
            )

        output = self._ensure_camera_created()
        output.hasUnreadData(True)
        environment = agxSensor.Environment.getOrCreate(simulation())
        output.setManualCapture()
        try:
            for _ in range(8):
                output.capture()
                environment.updateGraphics(simulation().getRenderManager())
                render()
                if output.hasUnreadData(False):
                    self._latest_frame = self._read_frame().copy()
                    return
        finally:
            output.setConstantCapture(
                1.0 / self.cfg.update_period if self.cfg.update_period > 0 else 1.0 / simulation().getTimeStep()
            )
        raise RuntimeError(
            "Camera did not produce an initial frame; enable rendering before requesting camera observations."
        )

    def _read_frame(self) -> np.ndarray:
        """Return a copy of the latest frame received from agxRender."""
        output = self._ensure_camera_created()
        if not output.hasUnreadData(True):
            return self._latest_frame

        if self.cfg.depth_camera:
            return np.frombuffer(output.view1F32().buffer(), dtype=np.float32).reshape(self.cfg.height, self.cfg.width)
        return np.frombuffer(output.view3U8().buffer(), dtype=np.uint8).reshape(self.cfg.height, self.cfg.width, 3)
