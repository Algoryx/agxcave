import logging
import os
from typing import Any, Dict, Tuple

import agx
import agxOpenPLX
from openplx.Physics.Signals import (
    RealInputSignal,
    Vec3InputSignal,
    RealRangeInputSignal,
    BoolInputSignal,
    IntInputSignal,
)
import openplx
from agxPythonModules.openplx.control import PyControlInterface
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

logger = logging.getLogger(__name__)

OPENPLX_SIGNAL_BACKEND_ENV = "AGXCAVE_OPENPLX_SIGNAL_BACKEND"
QUEUE_BACKEND = "queue"
CONTROL_BACKEND = "control"


def get_openplx_signal_backend() -> str:
    """Return the configured OpenPLX signal backend."""
    backend = os.environ.get(OPENPLX_SIGNAL_BACKEND_ENV, CONTROL_BACKEND).lower()
    if backend not in (QUEUE_BACKEND, CONTROL_BACKEND):
        raise ValueError(
            f"Unsupported {OPENPLX_SIGNAL_BACKEND_ENV}={backend!r}. Expected {CONTROL_BACKEND!r} or {QUEUE_BACKEND!r}."
        )
    return backend


class Signals(DeallocateableStepEventListener):
    # TODO We will remove this when signal.is_x is available for these types.
    _EXTRACTORS: Tuple[str, ...] = ("as_real", "as_int", "as_bool", "as_vec2", "as_vec3")

    def __init__(self, plx_load_result: agxOpenPLX.LoadResult, signal_interface: str):
        super().__init__()
        simulation().add(self)

        self._scene = plx_load_result.scene()
        self.interface = self._scene.getObject(signal_interface)
        if self.interface is None:
            raise RuntimeError(f"Could not find OpenPLX signal interface {signal_interface!r}.")
        self._backend = get_openplx_signal_backend()
        if self._backend == QUEUE_BACKEND:
            self._inq = plx_load_result.getInputSignalQueue()
            self._outq = plx_load_result.getOutputSignalQueue()
            self._control = None
        elif self._backend == CONTROL_BACKEND:
            self._inq = None
            self._outq = None
            self._control = PyControlInterface(
                plx_load_result,
                self.interface,
                collapse_single_field_controls=True,
            )
        self.inputs = self.interface.getInputs()
        self.outputs = self.interface.getOutputs()
        self.output_values: Dict[str, Any] = dict.fromkeys(self.outputs, None)

    def post(self, _):
        self._update_outputs()

    def _update_outputs(self):
        if self._backend == QUEUE_BACKEND:
            self._update_outputs_from_queue()
            return

        for key in self.outputs:
            try:
                assert self._control is not None
                self.output_values[key] = self._control.read(key)
            except Exception as e:
                logger.debug("Failed to read OpenPLX control output %r: %s", key, e)

    def _update_outputs_from_queue(self):
        assert self._outq is not None
        output_values = self._outq.getSignalsForInterface(self.interface)

        for key, signal in output_values.items():
            for method in self._EXTRACTORS:
                try:
                    extractor = getattr(signal, method)
                    self.output_values[key] = extractor()
                    break
                except RuntimeError:
                    pass

    def get_output_dict(self, *keys) -> Dict:
        return {k: self.output_values[k] for k in keys}

    def get_outputs(self, *keys):
        return [self.output_values[k] for k in keys]

    def get_output(self, key):
        return self.output_values[key]

    def send(self, key: str, value):
        if key not in self.inputs:
            raise KeyError(f"No input registered under key: {key}")

        if self._backend == QUEUE_BACKEND:
            self._send_to_queue(key, value)
            return

        errors: list[str] = []
        for payload in self._control_payloads(value):
            try:
                assert self._control is not None
                ok = self._control.write(key, payload)
                if not ok:
                    errors.append(f"{payload!r}: write returned False")
                    continue
                self._control.heap_if.flush()
                return
            except Exception as e:
                errors.append(f"{payload!r}: {e}")

        joined = "\n  ".join(errors)
        raise RuntimeError(f"Failed to write OpenPLX control input {key!r}:\n  {joined}")

    def _send_to_queue(self, key: str, value):
        assert self._inq is not None
        if isinstance(value, openplx.Math.Vec3):
            sig = Vec3InputSignal.create(value, self.inputs[key])
        elif isinstance(value, agx.Vec3):
            plx_value = openplx.Math.Vec3.from_xyz(value.x(), value.y(), value.z())
            sig = Vec3InputSignal.create(plx_value, self.inputs[key])
        elif isinstance(value, openplx.Math.Vec2):
            sig = RealRangeInputSignal.create(value, self.inputs[key])
        elif isinstance(value, agx.Vec2):
            plx_value = openplx.Math.Vec2.from_xy(value.x(), value.y())
            sig = RealRangeInputSignal.create(plx_value, self.inputs[key])
        elif isinstance(value, bool):
            sig = BoolInputSignal.create(value, self.inputs[key])
        elif isinstance(value, int):
            sig = IntInputSignal.create(value, self.inputs[key])
        else:
            sig = RealInputSignal.create(value, self.inputs[key])
        self._inq.send(sig)

    def _control_payloads(self, value):
        """Return likely JSON payloads for OpenPLX control writes."""
        if isinstance(value, openplx.Math.Vec3):
            x, y, z = value.x(), value.y(), value.z()
            return ([x, y, z], {"x": x, "y": y, "z": z})
        elif isinstance(value, agx.Vec3):
            x, y, z = value.x(), value.y(), value.z()
            return ([x, y, z], {"x": x, "y": y, "z": z})
        elif isinstance(value, openplx.Math.Vec2):
            x, y = value.x(), value.y()
            return ({"min": x, "max": y}, {"lower": x, "upper": y}, {"x": x, "y": y}, [x, y])
        elif isinstance(value, agx.Vec2):
            x, y = value.x(), value.y()
            return ({"min": x, "max": y}, {"lower": x, "upper": y}, {"x": x, "y": y}, [x, y])
        return (value,)
