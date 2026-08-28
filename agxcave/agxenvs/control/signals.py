from typing import Dict, Any, Tuple
import logging
from openplx.Physics.Signals import (
    RealInputSignal,
    Vec3InputSignal,
    RealRangeInputSignal,
    BoolInputSignal,
    IntInputSignal,
)
import openplx
import agxOpenPLX
import agx
import agxSDK
from agxPythonModules.utils.environment import simulation

logger = logging.getLogger(__name__)


class Signals(agxSDK.StepEventListener):
    # TODO We will remove this when signal.is_x is available for these types.
    _EXTRACTORS: Tuple[str, ...] = ("as_real", "as_int", "as_bool", "as_vec2", "as_vec3")

    def __init__(self, plx_load_result: agxOpenPLX.LoadResult, signal_interface: str):
        self._closed = False
        super().__init__()
        self._sim = simulation()
        self._sim.add(self)

        self._scene = plx_load_result.scene()
        self._inq = plx_load_result.getInputSignalQueue()
        self._outq = plx_load_result.getOutputSignalQueue()

        self.interface = self._scene.getObject(signal_interface)
        self.inputs = self.interface.getInputs()
        self.outputs = self.interface.getOutputs()
        self.output_values: Dict[str, Any] = dict.fromkeys(self.outputs, None)

    def post(self, _):
        if self._closed:
            return
        self._update_outputs()

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        self._sim.removeEventListener(self)
        self._sim = None
        self._scene = None
        self._inq = None
        self._outq = None
        self.interface = None
        self.inputs = {}
        self.outputs = {}
        self.output_values = {}

    def _update_outputs(self):
        output_values = self._outq.getSignalsForInterface(self.interface)

        for key, signal in output_values.items():
            for method in self._EXTRACTORS:
                try:
                    extractor = getattr(signal, method)
                    self.output_values[key] = extractor()
                    break
                except RuntimeError as _:
                    pass
                    # logger.error("Extractor %s failed for key %r: %s", method, key, e)

    def get_output_dict(self, *keys) -> Dict:
        return {k: self.output_values[k] for k in keys}

    def get_outputs(self, *keys):
        return [self.output_values[k] for k in keys]

    def get_output(self, key):
        return self.output_values[key]

    def send(self, key: str, value):
        if key not in self.inputs:
            raise KeyError(f"No input registered under key: {key}")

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
