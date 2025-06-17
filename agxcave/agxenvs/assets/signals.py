from typing import Dict
from openplx.Physics.Signals import RealInputSignal, Vec3InputSignal, RealRangeInputSignal, BoolInputSignal, IntInputSignal
import openplx
import agx

class Signals:
    def __init__(self, plx_load_result, signal_interface: str):

        self._scene = plx_load_result.scene()
        self._inq = plx_load_result.getInputSignalQueue()
        self._outq = plx_load_result.getOutputSignalQueue()

        self.interface = self._scene.getObject(signal_interface)
        # entries = self.interface.get_entries()
        self.inputs = self.interface.getInputs()
        self.outputs = self.interface.getOutputs()
        self.output_values = {}
        for key, _ in self.outputs.items():
            self.output_values[key] = None
        # self.inputs = {alias: sgn_cls for alias, sgn_cls in entries if alias.startswith("_in")}
        # self.outputs = {alias: None for alias, _ in entries if alias.startswith("_out")}

    def update_outputs(self):
        output_values = self._outq.getSignalsForInterface(self.interface)
            
        for key, signal in output_values.items():
            try:
                if signal.is_real():
                    self.output_values[key] = signal.as_real()
                elif signal.is_int():
                    self.output_values[key] = signal.as_int()
                elif signal.is_bool():
                    self.output_values[key] = signal.as_bool()
                elif signal.is_vec2():
                    self.output_values[key] = signal.as_vec2()
                else:
                    self.output_values[key] = signal.as_vec3()
            except Exception as e:
                raise TypeError(f"Unsupported signal for key {key}: {type(signal)}") from e

    def get_output_dict(self, *keys) -> Dict:
        return {k: self.output_values[k] for k in keys}
    
    def get_outputs(self, *keys):
        return [self.output_values[k] for k in keys]
    
    def get_output(self, key):
        return self.output_values[key]

    def send(self, key: str, value):
        if key not in self.inputs:
            raise KeyError(f"No input registered under key '{key}'")
    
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
