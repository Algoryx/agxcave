from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias, cast, override

import agx
import agxRender
import agxSensor
import numpy as np
from agxPythonModules.agxRender.environment import simulation
from agxPythonModules.openplx.control import PyControlInterface
from openplx import Marshalling
from openplx.Physics.Signals import Output, SignalInterface
from openplx.Sensors.Signals import (
    CameraCaptureInput,
    CameraColorOutput,
    CameraColorOutputMatrix,
    CameraDepthOutput,
    CameraStereoDepthOutput,
)

from agxcave.agxenvs.assets import ASSETS_DIR
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXWithSignalInterfaceCfg

from .sensor import Sensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from agxOpenPLX import LoadResult
    from agxSDK import Assembly

    from .camera_cfg import AssetCameraCfg, CameraCfg, OpenPLXCameraCfg

type Image = np.ndarray[tuple[int, int, int], np.dtype]
type ChannelType = type[
    np.int8 | np.uint8 | np.int16 | np.uint16 | np.int32 | np.uint32 | np.float32 | np.int64 | np.uint64 | np.float64
]
# Use TypeAlias instead of type so that it can be used in isinstance().
CameraOutput: TypeAlias = CameraColorOutput | CameraDepthOutput | CameraStereoDepthOutput


class Camera(Sensor):
    """Camera base class."""

    cfg: CameraCfg

    def __init__(self, cfg: CameraCfg) -> None:
        super().__init__(cfg)

        self._initial_frame_renderer: Callable[[], None] | None = None
        self._latest_data: dict[str, Image | None] = {}

    @override
    def _initialize_impl(self) -> None:
        self._environment = agxSensor.Environment.getOrCreate(simulation())
        self._anchor = self.cfg.anchor.class_type(self.cfg.anchor)

    @property
    @override
    def data(self) -> dict[str, Image | None]:
        """Return the latest sample for each named camera output.

        Each frame is represented by an image of shape (H, W, C), where H and W
        are the height and width, and C is the number of channels, e.g., 3 for
        RGB and 1 for depth.

        When no fresh frame is available, the output is ``None`` unless
        ``hold_last_frame`` is enabled and a frame has arrived since reset.
        The configured update period controls sampling, while OpenPLX controls
        capture rates.
        """
        if self._initial_frame_renderer is not None:
            self._capture_initial_frame(self._initial_frame_renderer)
            self._initial_frame_renderer = None
            self._mark_buffers_updated()
        self._update_outdated_buffers()
        return self._latest_data

    @property
    @abstractmethod
    def output_names(self) -> Sequence[str]:
        """Names of all camera outputs."""

        raise NotImplementedError()

    @abstractmethod
    def get_resolution(self, output_name: str) -> agx.Vec2i:
        """Get resolution of specified output."""

        raise NotImplementedError()

    @abstractmethod
    def get_channel_type(self, output_name: str) -> ChannelType:
        """Get channel type of specified output."""

    @abstractmethod
    def get_channel_count(self, output_name: str) -> int:
        """Get channel count of specified output."""

        raise NotImplementedError()

    @override
    def attach_scene_geometry(self, register_geometry: Callable[[agxSensor.Environment], None]) -> None:
        register_geometry(self._environment)

    @override
    def reset(self) -> None:
        self.sync_to_mount()
        self._reset_buffers()

    @override
    def reset_after_relaxation(self, steps: int) -> None:
        # Skip sync_to_mount() to preserve the pose and velocities computed during relaxation.
        self._reset_buffers()

    @override
    def prepare_initial_observation(self, render: Callable[[], None]) -> None:
        """Defer rendering the settled scene until the first observation."""
        self._initial_frame_renderer = render

    def _capture_initial_frame(self, render: Callable[[], None]) -> None:
        render_manager = simulation().getRenderManager()
        if render_manager is None or not agxRender.getRuntimeFoundationStatus().renderContextReady:
            raise RuntimeError("Initial camera capture requires an active agxRender session.")

        # Frames can arrive between reset and the deferred initial observation.
        self._discard_unread_frames()

        frames: dict[str, Image | None] = dict.fromkeys(self.output_names)
        for _ in range(8):
            self._request_capture()
            self._environment.updateGraphics(render_manager)
            render()
            for name in self.output_names:
                frame = self._read(name)
                if frame is not None:
                    frames[name] = frame
            if all(frame is not None for frame in frames.values()):
                self._latest_data = frames
                return

        missing = [name for name, frame in frames.items() if frame is None]
        raise RuntimeError(f"Camera did not produce an initial frame for outputs {missing}")

    @abstractmethod
    def _request_capture(self) -> None:
        """Request a frame from all outputs without changing their capture rates."""

    def _reset_buffers(self) -> None:
        super().reset()
        self._initial_frame_renderer = None
        self._latest_data = {}
        self._discard_unread_frames()

    def _discard_unread_frames(self) -> None:
        for name in self.output_names:
            self._read(name, discard=True)

    @override
    def _update_buffers_impl(self) -> None:
        sample: dict[str, Image | None] = {}
        for name in self.output_names:
            frame = self._read(name)
            if frame is None and self.cfg.hold_last_frame:
                frame = self._latest_data.get(name)
            sample[name] = frame
        self._latest_data = sample

    @abstractmethod
    def _read(self, output_name: str, *, discard: bool = False) -> Image | None:
        """Consume the latest frame. Return a copy unless discarded or unavailable."""

        raise NotImplementedError()


class OpenPLXCamera(Camera):
    """Camera from an OpenPLX model."""

    cfg: OpenPLXCameraCfg

    _load_result: LoadResult | None
    _control_interface: PyControlInterface | None
    _outputs: dict[str, CameraOutput]

    def __init__(self, cfg: OpenPLXCameraCfg) -> None:
        super().__init__(cfg)

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Cameras capture their rendering backend at construction time. Register
        # before loading so cameras defined in the OpenPLX model use agxRender.
        agxRender.registerCameraSensorBackend()
        loader = self.cfg.plx_cfg.class_type(self.cfg.plx_cfg)
        # Keep the OpenPLX model alive while the control interface reads frames.
        self._load_result, assembly = loader.load()
        self._initialize_signals(self._load_result)
        self._attach_to_mount(assembly)

    def _initialize_signals(self, load_result: LoadResult) -> None:
        scene = load_result.scene()
        signal_interface_name = self.cfg.plx_cfg.signal_interface_name
        signal_interface = scene.getObject(signal_interface_name) if scene is not None else None
        if signal_interface is None:
            raise RuntimeError(f"Cannot find camera signal interface {signal_interface_name!r}")
        if not isinstance(signal_interface, SignalInterface):
            raise TypeError(f"Object {signal_interface_name!r} is not a signal interface")
        self._control_interface = PyControlInterface(
            load_result=load_result,
            interface=signal_interface,
            collapse_single_field_controls=True,
        )

        self._has_capture_input = isinstance(signal_interface.getInputs().get("capture"), CameraCaptureInput)
        if self._has_capture_input:
            # Work around AGX 2.50.0.0 leaving the CameraCaptureInput buffer size at zero,
            # which causes write("capture", True) to fail.
            marshalling = cast(Marshalling, self._control_interface.heap_if.prepare_write("capture"))
            marshalling.infer_buffer_size()

        self._outputs = {}
        outputs = cast(dict[str, Output], signal_interface.getOutputs())
        for output_name in self.cfg.output_names:
            output = outputs.get(output_name)
            if output is None:
                raise RuntimeError(f"Could not find camera output {output_name!r}")
            if not isinstance(output, CameraOutput):
                raise TypeError(f"Unsupported camera output {output_name!r} of type {type(output).__name__}")
            output = cast(CameraOutput, output)
            self._outputs[output_name] = output

    def _attach_to_mount(self, assembly: Assembly) -> None:
        # Get camera connector observer frame to attach to sensor anchor.
        assembly_name = assembly.getName()
        observer_frame_name = f"{assembly_name}.body.anchor_connector"
        connector_observer_frame = assembly.getObserverFrame(observer_frame_name)
        if connector_observer_frame is None:
            raise RuntimeError(f"Cannot find observer frame {observer_frame_name!r} in model")
        self._connector_observer_frame = connector_observer_frame

        # Align the connector first because the lock joint preserves the bodies' current relative pose.
        assembly_to_world = assembly.getTransform()
        world_to_connector = self._connector_observer_frame.getTransform().inverse()
        anchor_to_world = self._anchor.observer_frame.getTransform()
        assembly_to_connector = assembly_to_world * world_to_connector
        aligned_assembly_to_world = assembly_to_connector * anchor_to_world
        assembly.setTransform(aligned_assembly_to_world)

        body = connector_observer_frame.getRigidBody()
        if body is None:
            raise RuntimeError(f"Camera connector {observer_frame_name!r} must belong to a rigid body")
        self._camera_body = body
        self._mount_body = self._anchor.rigid_body
        world_to_mount = (
            self._mount_body.getTransform().inverse() if self._mount_body is not None else agx.AffineMatrix4x4()
        )
        # Cache the body-relative pose because the lock joint ignores later changes to the observer frame.
        self._camera_to_mount = self._camera_body.getTransform() * world_to_mount
        self.sync_to_mount()
        lock_joint = agx.LockJoint(self._camera_body, self._mount_body)
        if not simulation().add(lock_joint):
            raise RuntimeError("Failed to attach camera to its mount")

    @property
    @override
    def output_names(self) -> Sequence[str]:
        return self.cfg.output_names

    @override
    def get_resolution(self, output_name: str) -> agx.Vec2i:
        output = self._get_output(output_name)
        return agx.Vec2i(output.horizontal_resolution(), output.vertical_resolution())

    @override
    def get_channel_type(self, output_name: str) -> ChannelType:
        output = self._get_output(output_name)
        return _get_channel_type_as_numpy_type(output.channel_type())

    @override
    def get_channel_count(self, output_name: str) -> int:
        # Pyright can't resolve the camera outputs' inheritance chain through Output in the
        # OpenPLX stubs. Widen to object so it doesn't mark the depth case unreachable.
        output = cast(object, self._get_output(output_name))
        match output:
            case CameraColorOutput():
                color_mapping_matrix = cast(CameraColorOutputMatrix, output.matrix())
                return color_mapping_matrix.outputs()
            case CameraDepthOutput() | CameraStereoDepthOutput():
                return 1
            case _:
                raise NotImplementedError(f"Unsupported camera output type: {type(output).__name__}")

    @override
    def sync_to_mount(self) -> None:
        body = self._camera_body
        parent = self._mount_body
        if parent is not None:
            body.setTransform(self._camera_to_mount * parent.getTransform())
            angular_velocity = parent.getAngularVelocity()
            offset = body.getCmPosition() - parent.getCmPosition()
            body.setVelocity(parent.getVelocity() + angular_velocity.cross(offset))
            body.setAngularVelocity(angular_velocity)
        else:
            body.setTransform(self._camera_to_mount)
            body.setVelocity(agx.Vec3())
            body.setAngularVelocity(agx.Vec3())
            return

    @override
    def close(self) -> None:
        self._control_interface = None
        self._outputs.clear()
        self._load_result = None
        super().close()

    @override
    def _request_capture(self) -> None:
        if self._control_interface is None:
            raise RuntimeError("The camera is closed.")
        if not self._has_capture_input:
            raise RuntimeError("Initial observations require a CameraCaptureInput named 'capture'")
        if not self._control_interface.write("capture", True):
            raise RuntimeError("Failed to write the OpenPLX camera capture input")

    @override
    def _read(self, output_name: str, *, discard: bool = False) -> Image | None:
        if self._control_interface is None:
            raise RuntimeError("The camera is closed.")

        buffer = self._control_interface.read_as_memoryview(output_name)
        if buffer is None:
            raise ValueError(f"Cannot read camera output {output_name!r}")

        if discard or buffer.nbytes == 0:
            return None

        resolution = self.get_resolution(output_name)
        num_channels = self.get_channel_count(output_name)
        shape = (resolution.y(), resolution.x(), num_channels)
        numpy_type = self.get_channel_type(output_name)
        pixels = np.frombuffer(buffer, dtype=numpy_type).reshape(shape)
        # Must copy because the buffer is reused for each read.
        return pixels.copy()

    def _get_output(self, output_name: str) -> CameraOutput:
        output = self._outputs.get(output_name)
        if output is None:
            raise ValueError(f"Camera has no {output_name} output")
        return output


class AssetCamera(Camera):
    """Camera with a predefined OpenPLX model and output selection."""

    cfg: AssetCameraCfg

    def __init__(self, cfg: AssetCameraCfg) -> None:
        super().__init__(cfg)

    @override
    def _initialize_impl(self) -> None:
        # Import locally to avoid a circular dependency between the config and implementation files.
        from .camera_cfg import OpenPLXCameraCfg

        variants_directory = ASSETS_DIR / "cameras" / "Variants"
        variants_namespace = "AGXCaveCameras.Variants"
        model_name = "Camera"
        match self.cfg.asset_name.split():
            case ["basic"]:
                namespace = variants_namespace
                model_path = variants_directory / "BasicCamera.openplx"
                output_names = ("color_output",)
            case ["SICK" as manufacturer, product_name]:
                variant = product_name.replace("-", "_")
                namespace = f"{variants_namespace}.{manufacturer}.{variant}"
                model_path = variants_directory / manufacturer / variant / "Camera.openplx"
                output_names = ("color_output", "stereo_depth_output")
            case _:
                raise ValueError(f"Unknown camera asset {self.cfg.asset_name!r}")

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        camera_cfg = OpenPLXCameraCfg(
            anchor=self.cfg.anchor,
            plx_cfg=OpenPLXWithSignalInterfaceCfg(
                namespace=namespace,
                model_name=model_name,
                model_path=model_path,
                signal_interface_name="signal_interface",
            ),
            output_names=output_names,
        )
        # Only the internal camera creates an anchor and registers the backend.
        self._internal_camera = OpenPLXCamera(camera_cfg)
        self._anchor = self._internal_camera._anchor
        self._environment = self._internal_camera._environment

    @property
    @override
    def output_names(self) -> Sequence[str]:
        return self._internal_camera.output_names

    @override
    def get_resolution(self, output_name: str) -> agx.Vec2i:
        return self._internal_camera.get_resolution(output_name)

    @override
    def get_channel_type(self, output_name: str) -> ChannelType:
        return self._internal_camera.get_channel_type(output_name)

    @override
    def get_channel_count(self, output_name: str) -> int:
        return self._internal_camera.get_channel_count(output_name)

    @override
    def sync_to_mount(self) -> None:
        self._internal_camera.sync_to_mount()

    @override
    def close(self) -> None:
        self._internal_camera.close()
        super().close()

    @override
    def _request_capture(self) -> None:
        self._internal_camera._request_capture()

    @override
    def _read(self, output_name: str, *, discard: bool = False) -> Image | None:
        # The outer camera owns the sampling period and cached frames.
        return self._internal_camera._read(output_name, discard=discard)


def _get_channel_type_as_numpy_type(channel_type: int) -> ChannelType:
    """Mapping based on agxSensor::CameraColorOutput::ChannelType C++ enum."""
    match channel_type:
        case 1:
            return np.int8
        case 2:
            return np.uint8
        case 4:
            return np.int16
        case 5:
            return np.uint16
        case 7:
            return np.int32
        case 8:
            return np.uint32
        case 9:
            return np.float32
        case 10:
            return np.int64
        case 11:
            return np.uint64
        case 12:
            return np.float64
        case _:
            raise ValueError(f"Unsupported camera channel type: {channel_type!r}.")
