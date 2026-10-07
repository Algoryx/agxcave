import logging
from typing import Any, Dict

import agx
import agxOpenPLX
import openplx
from agxPythonModules.openplx.control import PyControlInterface
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

logger = logging.getLogger(__name__)


class Signals(DeallocateableStepEventListener):
    def __init__(self, plx_load_result: agxOpenPLX.LoadResult, signal_interface: str):
        super().__init__()
        simulation().add(self)

        self._scene = plx_load_result.scene()
        self.interface = self._scene.getObject(signal_interface)
        if self.interface is None:
            raise RuntimeError(f"Could not find OpenPLX signal interface {signal_interface!r}.")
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
        for key in self.outputs:
            try:
                self.output_values[key] = self._control.read(key)
            except Exception as e:
                logger.debug("Failed to read OpenPLX control output %r: %s", key, e)

    def get_output_dict(self, *keys) -> Dict:
        return {k: self.output_values[k] for k in keys}

    def get_outputs(self, *keys):
        return [self.output_values[k] for k in keys]

    def get_output(self, key):
        return self.output_values[key]

    def send(self, key: str, value):
        if key not in self.inputs:
            raise KeyError(f"No input registered under key: {key}")

        errors: list[str] = []
        for payload in self._control_payloads(value):
            try:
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
