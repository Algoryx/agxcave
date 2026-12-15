from __future__ import annotations

from typing import Any

import openplx.Control as Control
import openplx.DriveTrain as DriveTrain
import openplx.MachineModeling as MachineModeling
import openplx.Math as Math
import openplx.Physics as Physics
import openplx.Physics1D as Physics1D
import openplx.Physics3D as Physics3D
import openplx.Robotics as Robotics
import openplx.Sensors as Sensors
import openplx.Simulation as Simulation
import openplx.Terrain as Terrain
import openplx.Urdf as Urdf
import openplx.Vehicles as Vehicles
import openplx.Visuals as Visuals

# Keep the submodules exposed by the installed OpenPLX package visible to Pyright.
__all__ = [
    "Control",
    "DriveTrain",
    "MachineModeling",
    "Marshalling",
    "Math",
    "Object",
    "Physics",
    "Physics1D",
    "Physics3D",
    "Robotics",
    "Sensors",
    "Simulation",
    "Terrain",
    "Urdf",
    "Vehicles",
    "Visuals",
]

def __getattr__(name: str) -> Any: ...

class Marshalling:
    def infer_buffer_size(self) -> None: ...

class Object:
    def getName(self) -> str: ...
    def getObject(self, key: str) -> Object | None: ...
    def __getattr__(self, name: str) -> Any: ...
