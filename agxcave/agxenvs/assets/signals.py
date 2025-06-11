from typing import Dict
from openplx.Physics.Signals import RealInputSignal


class Signals:
    def __init__(self, plx_load_result, signal_interface: str):

        self._scene = plx_load_result.scene()
        self._inq = plx_load_result.getInputSignalQueue()
        self._outq = plx_load_result.getOutputSignalQueue()

        self.interface = self._scene.getObject(signal_interface)
        # entries = self.interface.get_entries()
        self.inputs = self.interface.getInputs()
        self.outputs = self.interface.getOutputs()
        # self.inputs = {alias: sgn_cls for alias, sgn_cls in entries if alias.startswith("_in")}
        # self.outputs = {alias: None for alias, _ in entries if alias.startswith("_out")}

    def update_outputs(self):
        output_values = self._outq.getSignalsForInterface(self.interface)
        for key, signal in output_values.items():
            try:
                if signal.is_real():
                    self.outputs[key] = signal.as_real()
                else:
                    self.outputs[key] = signal.as_vec3()
            except Exception as e:
                raise TypeError(f"Unsupported signal for key {key}: {type(signal)}") from e

    def get_output(self, *keys) -> Dict:
        return {k: self.outputs[k] for k in keys}

    def send(self, key: str, value):
        if key not in self.inputs:
            raise KeyError(f"No input registered under key '{key}'")
        sig = RealInputSignal.create(value, self.inputs[key])
        self._inq.send(sig)
