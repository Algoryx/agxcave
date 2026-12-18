import logging
from typing import Any, Dict

import agxOpenPLX
import openplx
from agxPythonModules.openplx.control import PyControlInterface
from agxPythonModules.agxRender.environment import simulation

from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

logger = logging.getLogger(__name__)


class Signals(DeallocateableStepEventListener):
    def __init__(self, plx_load_result: agxOpenPLX.LoadResult, signal_interface: str):
        super().__init__()
        simulation().add(self)

        self._scene = plx_load_result.scene()
        interface = self._scene.getObject(signal_interface) if self._scene is not None else None
        if interface is None:
            raise RuntimeError(f"Could not find OpenPLX signal interface {signal_interface!r}.")
        if not isinstance(interface, openplx.Physics.Signals.SignalInterface):
            raise TypeError(f"Object {signal_interface!r} is not a signal interface")
        self.interface = interface
        self._control = PyControlInterface(
            plx_load_result,
            self.interface,
            collapse_single_field_controls=True,
        )
        self.inputs = self.interface.getInputs()
        self.outputs = self.interface.getOutputs()
        self.output_values: Dict[str, Any] = dict.fromkeys(self.outputs, None)

    def post(self, time):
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

        try:
            ok = self._control.write(key, value)
        except Exception as e:
            raise RuntimeError(f"Failed to write OpenPLX control input {key!r}: {e}") from e
        if not ok:
            raise RuntimeError(f"Failed to write OpenPLX control input {key!r}: write returned False")
        self._control.heap_if.flush()
